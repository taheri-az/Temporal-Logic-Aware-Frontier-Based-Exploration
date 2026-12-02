"""
Headless run + save, called by the app in a separate process.
  python app_render.py <scenario.json> <outdir>
"""
import json
import os
import sys

import scenario as S


def main():
    path, outdir = sys.argv[1], sys.argv[2]
    scn = S.load(path)
    os.makedirs(outdir, exist_ok=True)
    S.save(scn, os.path.join(outdir, 'scenario.json'))
    env = S.build(scn)
    task = S.make_task(scn)
    chk = S.check(scn, env, task)
    env, task, r = S.run(scn, env, task, record=True)
    summ = S.summary(scn, env, task, r, chk)
    with open(os.path.join(outdir, 'summary.json'), 'w') as f:
        json.dump(dict(summary=summ, check={k: v for k, v in chk.items()}), f, indent=1, default=str)
    with open(os.path.join(outdir, 'log.txt'), 'w') as f:
        for d in r['decisions']:
            if d['kind'] == 'frontier':
                f.write(f"at {d['at']} (q={d['q']}): frontier {d['target']} V={d['V']:.3f} planned q={d['q_planned']}"
                        f"{' COMMIT' if d['commit'] else ''} [{d['n_frontiers']} frontiers: {d['n_valid']} valid, "
                        f"{d['n_frontiers'] - d['n_valid']} with V = -inf, {d['n_commit_only']} commit-only]\n")
            else:
                f.write(f"at {d['at']} (q={d['q']}): accepting path -> {d['target']}\n")
        f.write(f"\n{json.dumps(summ)}\ntrajectory: {r['traj']}\n")
    S.render(scn, env, task, r, outdir)
    print('DONE', outdir)


if __name__ == '__main__':
    main()
