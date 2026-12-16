"""One TextWorld episode per process. Keep native stdout off the JSON pipe."""
import json
import os
import sys


def main():
    pipe = os.fdopen(os.dup(1), "w", encoding="utf8")
    os.dup2(2, 1)
    from rsiforteaching.integrations.alfworld import environment

    env = environment(sys.argv[1], int(sys.argv[2]))
    try:
        obs, _ = env.reset()
        print(json.dumps({"observation": obs[0]}), file=pipe, flush=True)
        for line in sys.stdin:
            obs, _, done, info = env.step([json.loads(line)])
            print(json.dumps(dict(observation=obs[0], done=bool(done[0]),
                                  won=bool(info["won"][0]))), file=pipe, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
