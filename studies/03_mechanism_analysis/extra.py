"""Post-hoc additional direct ridge values for all remaining sizes."""

from common import *


def more(task):
    g, s, n = task
    reg, seed, tr, test = dataset(g, s, n)
    learners.reg = Ridge
    start = time.process_time()
    m = learners.FQI(seed).fit(tr)
    cpu = time.process_time() - start
    val = evaluate(m, reg, test)[0]
    oracle = env.evaluate(*test, reg, 2)[0].mean()
    return [g, s, n, "ridge", val, oracle, oracle - val, cpu, 0, 0]


if __name__ == "__main__":
    with open("extra.csv", "w") as f, ProcessPoolExecutor(max_workers=2) as pool:
        w = csv.writer(f)
        w.writerow(
            "regime seed N method success oracle regret train_cpu_sec max_q_gap grid_action_disagreements".split()
        )
        for row in pool.map(
            more, itertools.product(names, range(16), [500, 1000, 4000, 8000])
        ):
            w.writerow(row)
