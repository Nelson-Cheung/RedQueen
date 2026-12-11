/* The C backend calls this instead of aborting. The kernel path checks
 * the integer return code and does not print.
 */
void TVMFFIErrorSetRaisedFromCStrParts(const char *kind, const char **parts, int n)
{
	(void)kind;
	(void)parts;
	(void)n;
}
