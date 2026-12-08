import copy
import re
from pathlib import Path
import yaml

FPATH_BASE = Path("config.yaml")
DPATH_CONFIGS = Path("n10_configs")

NAME_PATTERN = "output/n10_eps_{eps}_seed_{seed}"
NAME_REGEX = re.compile(r"^output/n10_eps_(\d+|none)_seed_\d+$")

EPSILONS = [1, 2, 4, 8, 16, 32, "none"]
SEEDS = [1,2,3,4,5]


def main() -> None:
    base = yaml.safe_load(FPATH_BASE.read_text())
    DPATH_CONFIGS.mkdir(exist_ok=True)

    i = 0
    for epsilon in EPSILONS:
        for seed in SEEDS:
            cfg = copy.deepcopy(base)
            output_dir = NAME_PATTERN.format(eps=epsilon, seed=seed)
            assert NAME_REGEX.match(output_dir), output_dir

            cfg["run"]["output_dir"] = output_dir
            cfg["run"]["seed"] = seed

            if epsilon == "none":
                cfg["training"]["dp"]["enabled"] = False
            else:
                cfg["training"]["dp"]["enabled"] = True
                cfg["training"]["dp"]["target_epsilon"] = float(epsilon)

            fpath = DPATH_CONFIGS / f"config_{i:02d}.yaml"
            fpath.write_text(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None))
            print(f"{fpath}  ->  {output_dir}  (eps={epsilon}, seed={seed})")
            i += 1

    print(f"\nwrote {i} configs -> use #SBATCH --array=0-{i - 1}")

if __name__ == "__main__":
    main()
