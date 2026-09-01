# Automated Test Failure Analysis

**Generated:** 2026-07-13T06:15:19.061253+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/29227798576

## Summary

- Total Jobs: 30
- Failed Jobs: 2

## Failed Jobs

### 1. user_firedrake_tests

- **Job ID:** 86745480947
- **Started:** 2026-07-13T06:02:03Z
- **Completed:** 2026-07-13T06:09:11Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/29227798576/job/86745480947)

#### Error Details

**Error 1:**
```
2026-07-13T06:03:30.5069717Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-07-13T06:03:30.5070349Z 
2026-07-13T06:03:33.7910122Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-07-13T06:03:33.8129412Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-07-13T06:03:33.8220323Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-07-13T06:06:08.5016189Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-07-13T06:06:10.5619657Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-13T06:06:10.6207840Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-13T06:06:10.6430850Z ../../
```

**Error 3:**
```
2026-07-13T06:06:10.5619657Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-13T06:06:10.6207840Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-13T06:06:10.6430850Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-13T06:06:10.6669259Z ../../../../reposi
```

**Error 4:**
```
2026-07-13T06:06:10.6207840Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-13T06:06:10.6430850Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-13T06:06:10.6669259Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-13T06:06:10.6901960Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-07-13T06:06:10.6430850Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-13T06:06:10.6669259Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-13T06:06:10.6901960Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-07-13T06:06:10.7134759Z ../../../../repositories/py
```

### 2. user_cpu_tests_linux (mpi4py, 3.12)

- **Job ID:** 86745481199
- **Started:** 2026-07-13T06:02:03Z
- **Completed:** 2026-07-13T06:14:20Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/29227798576/job/86745481199)

#### Error Details

**Error 1:**
```
2026-07-13T06:14:17.5689184Z                     res = fixturedef.cached_result[0]
2026-07-13T06:14:17.5689696Z >                   pickle.dump(res, f)
2026-07-13T06:14:17.5690557Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-13T06:14:17.5691292Z 
2026-07-13T06:14:17.5691921Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-07-13T06:14:17.5796416Z                     res = fixturedef.cached_result[0]
2026-07-13T06:14:17.5796940Z >                   pickle.dump(res, f)
2026-07-13T06:14:17.5797801Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-13T06:14:17.5798552Z 
2026-07-13T06:14:17.5799168Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-07-13T06:14:17.5894682Z                     res = fixturedef.cached_result[0]
2026-07-13T06:14:17.5894973Z >                   pickle.dump(res, f)
2026-07-13T06:14:17.5895446Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-13T06:14:17.5895834Z 
2026-07-13T06:14:17.5896176Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-07-13T06:14:17.5953954Z                     res = fixturedef.cached_result[0]
2026-07-13T06:14:17.5954238Z >                   pickle.dump(res, f)
2026-07-13T06:14:17.5954703Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-13T06:14:17.5955098Z 
2026-07-13T06:14:17.5955425Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-07-13T06:14:17.6014382Z                     res = fixturedef.cached_result[0]
2026-07-13T06:14:17.6014673Z >                   pickle.dump(res, f)
2026-07-13T06:14:17.6015132Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-13T06:14:17.6015526Z 
2026-07-13T06:14:17.6015852Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

## Recommended Actions

1. Review the error messages above
2. Check if this is a known issue in recent commits
3. Review the full logs linked above for complete context
4. Consider if this is related to:
   - Dependency updates (check recent dependency changes)
   - Environment configuration issues
   - Test infrastructure problems
   - Flaky tests that need to be fixed
5. If needed, manually investigate and apply fixes to this PR

## How to Use This PR

This PR was automatically created to help investigate test failures. You can:

- Use this PR to track the investigation
- Add commits with fixes directly to this branch
- Close this PR if the issue is resolved elsewhere
- Convert this to an issue if it needs more discussion
