"""Per-iteration values from a train_policy.py log (.out): prints key columns, writes all values to a CSV.
Usage: python scripts/pipeline/extract_log_table.py LOG.out [EVERY]   (EVERY: print every n-th iteration, default 5)"""
import csv, re, sys
log = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 5
text = open(log, errors="replace").read().replace("\r", "\n")
rows, cur, group = [], {}, ""
for line in text.split("\n"):
    s = line.strip()
    if s and set(s) <= {"-"}:                      # table border
        if "run_iter" in cur:
            rows.append(cur); cur = {}
        continue
    m = re.match(r"^\|(.*?)\|(.*?)\|$", line)
    if not m:
        continue
    raw, val = m.group(1), m.group(2).strip()
    if not val:                                     # group header such as "forward/"
        group = raw.strip(); continue
    cur[(group + raw.strip()) if raw.startswith("    ") else raw.strip()] = val
if not rows:
    sys.exit("no iteration tables found in " + log)
out = log.rsplit(".", 1)[0] + "_iterations.csv"
keys = sorted({k for r in rows for k in r})
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
show = ["run_iter", "time(m)", "forward/average_cost", "forward/average_cost_agent0", "forward/average_cost_agent1",
        "forward/nu", "forward/nu_agent0", "forward/nu_agent1", "forward/std", "forward/std_agent0", "forward/std_agent1",
        "forward/early_stop_epoch", "forward/early_stop_epoch_agent0", "forward/early_stop_epoch_agent1", "true/mean_reward"]
show = [k for k in show if k in keys]
print(" | ".join(k.replace("forward/", "") for k in show))
for i, r in enumerate(rows):
    if i % every == 0 or i == len(rows) - 1 or r.get("run_iter") in ("0", "1"):
        print(" | ".join(r.get(k, "") for k in show))
print("{0} iteration tables; all values in {1}".format(len(rows), out))
