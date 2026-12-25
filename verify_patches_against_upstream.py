#!/usr/bin/env python3
"""
Verify that our 3 minimal patches (regret_patched, push_sum_guarded, causal_estimate_fast)
pass 100% of DartLab-Genome's 30 upstream unit tests with zero regressions.
"""
import os
import sys
import unittest

ENGINE_DIR = os.environ.get(
    "DARTLAB_ENGINE_DIR",
    "./DartLab-Genome/engines/six-engine-preview",
)
sys.path.insert(0, ENGINE_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import causal
import push_sum
import regret_matching
from break_suite_1617 import causal_estimate_fast, push_sum_guarded, regret_patched


def main():
    # Monkey-patch the 3 functions in-memory (leaves upstream clone untouched!)
    regret_matching.regret = regret_patched
    push_sum.push_sum = push_sum_guarded
    causal.estimate = causal_estimate_fast

    loader = unittest.TestLoader()
    suite = loader.discover(ENGINE_DIR, pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    print(f"\nPATCHED UPSTREAM REGRESSION CHECK: ran={result.testsRun}, failures={len(result.failures)}, errors={len(result.errors)}")
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
