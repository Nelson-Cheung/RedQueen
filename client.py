#!/usr/bin/env python3
"""UDP flood for the XDP inference path. Start this on the server.

It SSHes to --client:<client-port>, compiles a sendmmsg sender there, and
that host sends UDP to --server:<server-port>. XDP drops those packets, so
nothing is received back.

  python3 client.py --client 10.0.0.2 --client-port 22 \\
      --server 10.0.0.1 --server-port 3000
"""
import argparse
import getpass
import hashlib
import shlex
import subprocess
import sys

C_CLIENT_SRC = r'''
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define MAX_BATCH   64
#define MAX_PAYLOAD 1400

struct cfg {
    const char *server;
    int port;
    int workers;
    int conns;
    int batch;
    int payload_size;
    int target_pps;
    double warmup_s;
    double duration_s;
};

struct thread_res {
    uint64_t tx_pkts;
    uint64_t tx_bytes;
    uint64_t tx_errors;
};

struct worker_arg {
    int wid;
    const struct cfg *c;
    struct sockaddr_in srv;
    struct thread_res res;
};

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void *flood_worker(void *argp)
{
    struct worker_arg *wa = argp;
    const struct cfg *c = wa->c;
    int nslots = c->conns > 0 ? c->conns : 1;
    int batch = c->batch;
    int pay_len = c->payload_size;
    int *fds;
    unsigned char (*tx_bufs)[MAX_PAYLOAD];
    struct iovec *tx_iov;
    struct mmsghdr *tx_msgs;
    double per_worker_pps, ns_per_batch;
    uint64_t t_start, t_warmup, t_end, next_send_ns;
    int sidx = 0;

    if (batch < 1)
        batch = 1;
    if (batch > MAX_BATCH)
        batch = MAX_BATCH;
    if (pay_len < 1)
        pay_len = 1;
    if (pay_len > MAX_PAYLOAD)
        pay_len = MAX_PAYLOAD;

    fds = calloc((size_t)nslots, sizeof(*fds));
    tx_bufs = calloc((size_t)batch, MAX_PAYLOAD);
    tx_iov = calloc((size_t)batch, sizeof(*tx_iov));
    tx_msgs = calloc((size_t)batch, sizeof(*tx_msgs));
    if (!fds || !tx_bufs || !tx_iov || !tx_msgs) {
        fprintf(stderr, "worker %d: out of memory\n", wa->wid);
        exit(1);
    }

    for (int i = 0; i < nslots; i++) {
        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        int fl, sbuf = 8 << 20;
        if (fd < 0) {
            perror("socket");
            exit(1);
        }
        fl = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sbuf, sizeof(sbuf));
        if (connect(fd, (const struct sockaddr *)&wa->srv, sizeof(wa->srv)) != 0) {
            perror("connect");
            exit(1);
        }
        fds[i] = fd;
    }

    memset(tx_bufs, 0x41 + (wa->wid % 26), (size_t)batch * MAX_PAYLOAD);
    for (int k = 0; k < batch; k++) {
        tx_iov[k].iov_base = tx_bufs[k];
        tx_iov[k].iov_len = (size_t)pay_len;
        tx_msgs[k].msg_hdr.msg_iov = &tx_iov[k];
        tx_msgs[k].msg_hdr.msg_iovlen = 1;
    }

    per_worker_pps = c->target_pps > 0 ? (double)c->target_pps / (double)c->workers : 0.0;
    ns_per_batch = per_worker_pps > 0.0 ? (double)batch * 1e9 / per_worker_pps : 0.0;

    t_start = now_ns();
    t_warmup = t_start + (uint64_t)(c->warmup_s * 1e9);
    t_end = t_warmup + (uint64_t)(c->duration_s * 1e9);
    next_send_ns = t_start;

    for (;;) {
        uint64_t tnow = now_ns();
        int fd, sent, recording;

        if (tnow >= t_end)
            break;
        if (ns_per_batch > 0.0) {
            if (tnow < next_send_ns) {
                uint64_t wait_ns = next_send_ns - tnow;
                if (wait_ns > 50000ull) {
                    struct timespec req = {
                        .tv_sec = (time_t)(wait_ns / 1000000000ull),
                        .tv_nsec = (long)(wait_ns % 1000000000ull),
                    };
                    nanosleep(&req, NULL);
                }
                continue;
            }
            next_send_ns += (uint64_t)ns_per_batch;
            if (next_send_ns + 10000000ull < tnow)
                next_send_ns = tnow;
        }

        fd = fds[sidx];
        sidx = (sidx + 1 == nslots) ? 0 : sidx + 1;
        sent = sendmmsg(fd, tx_msgs, (unsigned int)batch, MSG_DONTWAIT);
        recording = tnow >= t_warmup && tnow < t_end;
        if (sent > 0) {
            if (recording) {
                wa->res.tx_pkts += (uint64_t)sent;
                wa->res.tx_bytes += (uint64_t)sent * (uint64_t)pay_len;
            }
        } else if (recording && errno != EAGAIN && errno != EWOULDBLOCK) {
            wa->res.tx_errors++;
        }
    }

    for (int i = 0; i < nslots; i++)
        close(fds[i]);
    free(fds);
    free(tx_bufs);
    free(tx_iov);
    free(tx_msgs);
    return NULL;
}

int main(int argc, char **argv)
{
    struct cfg c = {
        .server = "127.0.0.1",
        .port = 3000,
        .workers = 8,
        .conns = 4,
        .batch = 64,
        .payload_size = 22,
        .target_pps = 0,
        .warmup_s = 1.0,
        .duration_s = 10.0,
    };
    struct sockaddr_in srv;
    pthread_t *tids;
    struct worker_arg *was;
    uint64_t tx_pkts = 0, tx_bytes = 0, tx_err = 0;
    double tx_pps, wire_gbps;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--server") && i + 1 < argc)
            c.server = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc)
            c.port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc)
            c.workers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--conns") && i + 1 < argc)
            c.conns = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc)
            c.batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--payload-size") && i + 1 < argc)
            c.payload_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--target-pps") && i + 1 < argc)
            c.target_pps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc)
            c.warmup_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--duration") && i + 1 < argc)
            c.duration_s = atof(argv[++i]);
    }
    if (c.workers < 1 || c.port < 1 || c.port > 65535 || c.duration_s <= 0) {
        fprintf(stderr, "bad workers, port, or duration\n");
        return 1;
    }

    memset(&srv, 0, sizeof(srv));
    srv.sin_family = AF_INET;
    srv.sin_port = htons((uint16_t)c.port);
    if (inet_pton(AF_INET, c.server, &srv.sin_addr) != 1) {
        fprintf(stderr, "bad server IP %s\n", c.server);
        return 1;
    }

    printf("udp %s:%d  workers=%d conns=%d batch=%d payload=%dB warmup=%.1fs duration=%.1fs\n",
           c.server, c.port, c.workers, c.conns, c.batch, c.payload_size,
           c.warmup_s, c.duration_s);
    fflush(stdout);

    tids = calloc((size_t)c.workers, sizeof(*tids));
    was = calloc((size_t)c.workers, sizeof(*was));
    for (int i = 0; i < c.workers; i++) {
        was[i].wid = i;
        was[i].c = &c;
        was[i].srv = srv;
        pthread_create(&tids[i], NULL, flood_worker, &was[i]);
    }
    for (int i = 0; i < c.workers; i++) {
        pthread_join(tids[i], NULL);
        tx_pkts += was[i].res.tx_pkts;
        tx_bytes += was[i].res.tx_bytes;
        tx_err += was[i].res.tx_errors;
    }

    tx_pps = (double)tx_pkts / c.duration_s;
    wire_gbps = (double)tx_pkts * (double)(c.payload_size + 42) * 8.0 / c.duration_s / 1e9;
    printf("tx %llu pkts  %.3f Mpps  %.2f Gbps  errors=%llu\n",
           (unsigned long long)tx_pkts, tx_pps / 1e6, wire_gbps,
           (unsigned long long)tx_err);
    free(tids);
    free(was);
    return 0;
}
'''


def build_ssh_base(args):
    cmd = [
        "ssh",
        "-p", str(args.client_port),
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=5",
    ]
    if args.ssh_key:
        cmd += ["-i", args.ssh_key]
    cmd.append(f"{args.client_user}@{args.client}")
    return cmd


def run_cmd(cmd, stdin_data=None):
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_data is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    out, _ = proc.communicate(input=stdin_data)
    return proc.returncode, out


def main():
    p = argparse.ArgumentParser(
        description="Run on the server: SSH to the client, then send UDP back here"
    )
    p.add_argument("--client", required=True, help="Client address to SSH to")
    p.add_argument("--client-port", type=int, required=True, help="SSH port of --client")
    p.add_argument("--client-user", default=getpass.getuser(), help="SSH user of --client")
    p.add_argument("--ssh-key", default=None, help="SSH private key")
    p.add_argument("--server", required=True, help="This host's address, where UDP is sent")
    p.add_argument("--server-port", type=int, required=True, help="Destination UDP port on this host")
    p.add_argument("--workers", type=int, default=8, help="Sender threads")
    p.add_argument("--conns", type=int, default=4, help="UDP sockets per thread")
    p.add_argument("--batch", type=int, default=64, help="sendmmsg batch size")
    p.add_argument("--payload-size", type=int, default=22,
                   help="UDP payload bytes; 22 makes a 64-byte frame")
    p.add_argument("--target-pps", type=int, default=0, help="Cap, 0 means as fast as possible")
    p.add_argument("--warmup", type=float, default=1.0, help="Seconds excluded from the result")
    p.add_argument("--duration", type=float, default=10.0, help="Measured seconds")
    args = p.parse_args()

    if args.server_port < 1 or args.server_port > 65535:
        p.error("bad --server-port")

    src_hash = hashlib.sha256(C_CLIENT_SRC.encode()).hexdigest()[:12]
    bin_path = f"/tmp/nn_ebpf_client_{src_hash}"
    bench_args = [
        "--server", args.server,
        "--port", str(args.server_port),
        "--workers", str(args.workers),
        "--conns", str(args.conns),
        "--batch", str(args.batch),
        "--payload-size", str(args.payload_size),
        "--target-pps", str(args.target_pps),
        "--warmup", str(args.warmup),
        "--duration", str(args.duration),
    ]
    quoted = " ".join(shlex.quote(a) for a in bench_args)
    build_and_run = (
        f"set -e; "
        f"if [ ! -x {bin_path} ]; then "
        f"  cat > {bin_path}.c; "
        f"  gcc -O3 -pthread -Wall {bin_path}.c -o {bin_path}; "
        f"  rm -f {bin_path}.c; "
        f"else cat >/dev/null; fi; "
        f"exec {bin_path} {quoted}"
    )

    print(f"ssh {args.client_user}@{args.client}:{args.client_port} "
          f"send udp -> {args.server}:{args.server_port}")
    rc, out = run_cmd(build_ssh_base(args) + [build_and_run], stdin_data=C_CLIENT_SRC)
    print(out, end="")
    sys.exit(rc)


if __name__ == "__main__":
    main()
