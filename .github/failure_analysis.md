# Automated Test Failure Analysis

**Generated:** 2026-07-20T06:19:41.273275+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/29720540760

## Summary

- Total Jobs: 30
- Failed Jobs: 3

## Failed Jobs

### 1. user_firedrake_tests

- **Job ID:** 88282519061
- **Started:** 2026-07-20T06:02:23Z
- **Completed:** 2026-07-20T06:09:26Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/29720540760/job/88282519061)

#### Error Details

**Error 1:**
```
2026-07-20T06:03:43.4697592Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-07-20T06:03:43.4698006Z 
2026-07-20T06:03:46.8109356Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-07-20T06:03:46.8335441Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-07-20T06:03:46.8428362Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-07-20T06:06:23.6231258Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-07-20T06:06:25.7122322Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-20T06:06:25.7720628Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-20T06:06:25.7965803Z ../../
```

**Error 3:**
```
2026-07-20T06:06:25.7122322Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-20T06:06:25.7720628Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-20T06:06:25.7965803Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-20T06:06:25.8211973Z ../../../../reposi
```

**Error 4:**
```
2026-07-20T06:06:25.7720628Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-20T06:06:25.7965803Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-20T06:06:25.8211973Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-20T06:06:25.8483718Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-07-20T06:06:25.7965803Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-20T06:06:25.8211973Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-20T06:06:25.8483718Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-07-20T06:06:25.8761434Z ../../../../repositories/py
```

### 2. user_monodomain_tests_linux

- **Job ID:** 88282519109
- **Started:** 2026-07-20T06:02:24Z
- **Completed:** 2026-07-20T06:03:16Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/29720540760/job/88282519109)

No specific error messages extracted. Check job logs for details.

### 3. user_cpu_tests_linux (mpi4py, 3.11)

- **Job ID:** 88282519251
- **Started:** 2026-07-20T06:02:25Z
- **Completed:** 2026-07-20T06:19:24Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/29720540760/job/88282519251)

#### Error Details

**Error 1:**
```
2026-07-20T06:19:20.4899019Z                     res = fixturedef.cached_result[0]
2026-07-20T06:19:20.4899520Z >                   pickle.dump(res, f)
2026-07-20T06:19:20.4900162Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-20T06:19:20.4900571Z 
2026-07-20T06:19:20.4900920Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-07-20T06:19:20.4966223Z                     res = fixturedef.cached_result[0]
2026-07-20T06:19:20.4966505Z >                   pickle.dump(res, f)
2026-07-20T06:19:20.4966979Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-20T06:19:20.4967384Z 
2026-07-20T06:19:20.4967990Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-07-20T06:19:20.5044251Z                     res = fixturedef.cached_result[0]
2026-07-20T06:19:20.5044532Z >                   pickle.dump(res, f)
2026-07-20T06:19:20.5045006Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-20T06:19:20.5045408Z 
2026-07-20T06:19:20.5045740Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-07-20T06:19:20.5103842Z                     res = fixturedef.cached_result[0]
2026-07-20T06:19:20.5104140Z >                   pickle.dump(res, f)
2026-07-20T06:19:20.5104618Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-20T06:19:20.5105021Z 
2026-07-20T06:19:20.5105347Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-07-20T06:19:20.5162835Z                     res = fixturedef.cached_result[0]
2026-07-20T06:19:20.5163122Z >                   pickle.dump(res, f)
2026-07-20T06:19:20.5163594Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-20T06:19:20.5163993Z 
2026-07-20T06:19:20.5164325Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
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
