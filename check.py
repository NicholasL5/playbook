"""Check your work: python check.py 03   (add --solution to test the solution)"""
import argparse
import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).parent / "modules"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", help="module number, for example 03")
    parser.add_argument("--solution", action="store_true", help="test solution.py instead")
    args = parser.parse_args()

    number = args.module.zfill(2)
    folders = sorted(ROOT.glob(f"{number}-*"))
    if not folders:
        sys.exit(f"No module {number}. Available: " + ", ".join(p.name for p in sorted(ROOT.iterdir())))
    folder = folders[0]
    target = "solution.py" if args.solution else "exercise.py"
    work = load(folder / target)
    checks = load(folder / "checks.py")

    names = [n for n in vars(checks) if n.startswith("check_")]
    passed = 0
    print(f"{folder.name}/{target}")
    for name in names:
        label = name.removeprefix("check_")
        try:
            getattr(checks, name)(work)
        except NotImplementedError:
            print(f"  TODO  {label}")
        except AssertionError as error:
            print(f"  FAIL  {label}: {error or 'wrong result'}")
        except Exception as error:
            line = traceback.extract_tb(error.__traceback__)[-1].lineno
            print(f"  FAIL  {label}: {type(error).__name__}: {error} (line {line})")
        else:
            passed += 1
            print(f"  PASS  {label}")
    print(f"{passed}/{len(names)} passed")
    return 0 if passed == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
