"""Query the public TAP service of the APPLAUSE plate archive."""
import re
import time
import urllib.parse
import urllib.request

URL = "https://www.plate-archive.org/tap/sync"


def query(text):
    """Return the rows of a query as lists of strings."""
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": text}).encode()
    for attempt in range(4):
        try:
            request = urllib.request.Request(URL, data, {"User-Agent": "research-client"})
            with urllib.request.urlopen(request, timeout=300) as answer:
                out = answer.read().decode("utf-8", "replace")
            status = re.search(r'QUERY_STATUS" value="(\w+)"', out)
            if status and status.group(1) in ("OK", "OVERFLOW"):
                return [[c.strip() for c in re.findall(r"<TD>(.*?)</TD>|<TD/>", row, re.S)] for row in re.findall(r"<TR>(.*?)</TR>", out, re.S)], status.group(1)
            error = out[:300]
        except OSError as failure:
            body = failure.read().decode("utf-8", "replace") if hasattr(failure, "read") else ""
            if "statement timeout" in body:
                raise TimeoutError(text[-120:]) from failure
            error = f"{failure} {body[:400]} QUERY: {text[-250:]}"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(error)
