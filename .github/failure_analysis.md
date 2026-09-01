# Automated Test Failure Analysis

**Generated:** 2026-07-06T06:43:08.271928+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/28772478978

## Summary

- Total Jobs: 30
- Failed Jobs: 4

## Failed Jobs

### 1. user_firedrake_tests

- **Job ID:** 85308932131
- **Started:** 2026-07-06T06:31:03Z
- **Completed:** 2026-07-06T06:38:26Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28772478978/job/85308932131)

#### Error Details

**Error 1:**
```
2026-07-06T06:32:29.7266017Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-07-06T06:32:29.7266592Z 
2026-07-06T06:32:33.2141463Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-07-06T06:32:33.2374855Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-07-06T06:32:33.2471870Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-07-06T06:35:14.6034278Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-07-06T06:35:16.8174241Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-06T06:35:16.8798056Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-06T06:35:16.9059358Z ../../
```

**Error 3:**
```
2026-07-06T06:35:16.8174241Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-06T06:35:16.8798056Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-06T06:35:16.9059358Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-06T06:35:16.9309787Z ../../../../reposi
```

**Error 4:**
```
2026-07-06T06:35:16.8798056Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-06T06:35:16.9059358Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-06T06:35:16.9309787Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-06T06:35:16.9568680Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-07-06T06:35:16.9059358Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-06T06:35:16.9309787Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-06T06:35:16.9568680Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-07-06T06:35:16.9831197Z ../../../../repositories/py
```

### 2. project_cpu_tests_linux (DAE)

- **Job ID:** 85308932189
- **Started:** 2026-07-06T06:31:02Z
- **Completed:** 2026-07-06T06:31:51Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28772478978/job/85308932189)

No specific error messages extracted. Check job logs for details.

### 3. user_cpu_tests_linux (mpi4py, 3.11)

- **Job ID:** 85308932330
- **Started:** 2026-07-06T06:31:02Z
- **Completed:** 2026-07-06T06:42:26Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28772478978/job/85308932330)

#### Error Details

**Error 1:**
```
2026-07-06T06:42:24.7261629Z                     res = fixturedef.cached_result[0]
2026-07-06T06:42:24.7262010Z >                   pickle.dump(res, f)
2026-07-06T06:42:24.7262721Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:42:24.7263162Z 
2026-07-06T06:42:24.7263510Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-07-06T06:42:24.7324412Z                     res = fixturedef.cached_result[0]
2026-07-06T06:42:24.7324694Z >                   pickle.dump(res, f)
2026-07-06T06:42:24.7325348Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:42:24.7325762Z 
2026-07-06T06:42:24.7326101Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-07-06T06:42:24.7390340Z                     res = fixturedef.cached_result[0]
2026-07-06T06:42:24.7390627Z >                   pickle.dump(res, f)
2026-07-06T06:42:24.7391101Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:42:24.7391503Z 
2026-07-06T06:42:24.7391834Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-07-06T06:42:24.7458177Z                     res = fixturedef.cached_result[0]
2026-07-06T06:42:24.7458459Z >                   pickle.dump(res, f)
2026-07-06T06:42:24.7458943Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:42:24.7459470Z 
2026-07-06T06:42:24.7459799Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-07-06T06:42:24.7517623Z                     res = fixturedef.cached_result[0]
2026-07-06T06:42:24.7517905Z >                   pickle.dump(res, f)
2026-07-06T06:42:24.7518386Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:42:24.7518791Z 
2026-07-06T06:42:24.7519115Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

### 4. user_cpu_tests_linux (mpi4py, 3.10)

- **Job ID:** 85308932333
- **Started:** 2026-07-06T06:31:01Z
- **Completed:** 2026-07-06T06:41:47Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28772478978/job/85308932333)

#### Error Details

**Error 1:**
```
2026-07-06T06:41:45.1708642Z                     res = fixturedef.cached_result[0]
2026-07-06T06:41:45.1709140Z >                   pickle.dump(res, f)
2026-07-06T06:41:45.1709963Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:41:45.1710669Z 
2026-07-06T06:41:45.1711243Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-07-06T06:41:45.1782035Z                     res = fixturedef.cached_result[0]
2026-07-06T06:41:45.1782515Z >                   pickle.dump(res, f)
2026-07-06T06:41:45.1783339Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:41:45.1784203Z 
2026-07-06T06:41:45.1784781Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-07-06T06:41:45.1860970Z                     res = fixturedef.cached_result[0]
2026-07-06T06:41:45.1861249Z >                   pickle.dump(res, f)
2026-07-06T06:41:45.1861731Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:41:45.1862126Z 
2026-07-06T06:41:45.1862464Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-07-06T06:41:45.1919425Z                     res = fixturedef.cached_result[0]
2026-07-06T06:41:45.1919706Z >                   pickle.dump(res, f)
2026-07-06T06:41:45.1920304Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:41:45.1920704Z 
2026-07-06T06:41:45.1921026Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-07-06T06:41:45.1978423Z                     res = fixturedef.cached_result[0]
2026-07-06T06:41:45.1978702Z >                   pickle.dump(res, f)
2026-07-06T06:41:45.1979174Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-06T06:41:45.1979571Z 
2026-07-06T06:41:45.1979892Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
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
