"""Query the public TAP service of the APPLAUSE plate archive."""
import re
import time
import urllib.parse
import urllib.request

URL = "https://www.plate-archive.org/tap/sync"


def query(text, maxrec=None):
    """Return the rows of a query as lists of strings, inspecting every QUERY_STATUS tag."""
    params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": text}
    if maxrec is not None:
        params["MAXREC"] = maxrec
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(4):
        try:
            request = urllib.request.Request(URL, data, {"User-Agent": "research-client"})
            with urllib.request.urlopen(request, timeout=300) as answer:
                out = answer.read().decode("utf-8", "replace")
            if "remaining connection slots" in out.lower():
                raise ConnectionError("APPLAUSE PostgreSQL connection slots exhausted; aborting politely.")
            statuses = re.findall(r'QUERY_STATUS"\s+value="(\w+)"', out)
            if statuses and "ERROR" not in statuses:
                final_status = "OVERFLOW" if "OVERFLOW" in statuses else statuses[-1]
                if final_status in ("OK", "OVERFLOW"):
                    rows = [[c.strip() for c in re.findall(r"<TD>(.*?)</TD>|<TD/>", row, re.S)]
                            for row in re.findall(r"<TR>(.*?)</TR>", out, re.S)]
                    return rows, final_status
            error = out[:300]
        except ConnectionError:
            raise
        except OSError as failure:
            body = failure.read().decode("utf-8", "replace") if hasattr(failure, "read") else ""
            if "remaining connection slots" in body.lower():
                raise ConnectionError("APPLAUSE PostgreSQL connection slots exhausted; aborting politely.") from failure
            if "statement timeout" in body:
                raise TimeoutError(text[-120:]) from failure
            error = f"{failure} {body[:400]} QUERY: {text[-250:]}"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(error)
