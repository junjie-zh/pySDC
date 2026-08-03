# Automated Test Failure Analysis

**Generated:** 2026-08-03T06:19:29.302670+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/30788900193

## Summary

- Total Jobs: 30
- Failed Jobs: 6

## Failed Jobs

### 1. user_firedrake_tests

- **Job ID:** 91608141223
- **Started:** 2026-08-03T06:03:06Z
- **Completed:** 2026-08-03T06:10:19Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30788900193/job/91608141223)

#### Error Details

**Error 1:**
```
2026-08-03T06:04:32.9500497Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-08-03T06:04:32.9500996Z 
2026-08-03T06:04:36.3611892Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-08-03T06:04:36.3846467Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-08-03T06:04:36.3937141Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-08-03T06:07:10.4663404Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-08-03T06:07:14.8241121Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-08-03T06:07:14.8884465Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-08-03T06:07:14.9133706Z ../../
```

**Error 3:**
```
2026-08-03T06:07:14.8241121Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-08-03T06:07:14.8884465Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-08-03T06:07:14.9133706Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-08-03T06:07:14.9377871Z ../../../../reposi
```

**Error 4:**
```
2026-08-03T06:07:14.8884465Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-08-03T06:07:14.9133706Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-08-03T06:07:14.9377871Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-08-03T06:07:14.9679173Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-08-03T06:07:14.9133706Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-08-03T06:07:14.9377871Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-08-03T06:07:14.9679173Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-08-03T06:07:14.9952955Z ../../../../repositories/py
```

### 2. project_cpu_tests_linux (parallelSDC_reloaded)

- **Job ID:** 91608141336
- **Started:** 2026-08-03T06:03:00Z
- **Completed:** 2026-08-03T06:03:50Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30788900193/job/91608141336)

No specific error messages extracted. Check job logs for details.

### 3. project_cpu_tests_linux (Resilience)

- **Job ID:** 91608141351
- **Started:** 2026-08-03T06:03:06Z
- **Completed:** 2026-08-03T06:03:56Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30788900193/job/91608141351)

No specific error messages extracted. Check job logs for details.

### 4. user_cpu_tests_linux (mpi4py, 3.11)

- **Job ID:** 91608141397
- **Started:** 2026-08-03T06:03:00Z
- **Completed:** 2026-08-03T06:18:48Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30788900193/job/91608141397)

#### Error Details

**Error 1:**
```
2026-08-03T06:18:45.5939156Z                     res = fixturedef.cached_result[0]
2026-08-03T06:18:45.5939575Z >                   pickle.dump(res, f)
2026-08-03T06:18:45.5940318Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:18:45.5940992Z 
2026-08-03T06:18:45.5941549Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-08-03T06:18:45.6034686Z                     res = fixturedef.cached_result[0]
2026-08-03T06:18:45.6035150Z >                   pickle.dump(res, f)
2026-08-03T06:18:45.6035938Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:18:45.6036604Z 
2026-08-03T06:18:45.6037173Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-08-03T06:18:45.6137930Z                     res = fixturedef.cached_result[0]
2026-08-03T06:18:45.6138327Z >                   pickle.dump(res, f)
2026-08-03T06:18:45.6139011Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:18:45.6139601Z 
2026-08-03T06:18:45.6140096Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-08-03T06:18:45.6223426Z                     res = fixturedef.cached_result[0]
2026-08-03T06:18:45.6223717Z >                   pickle.dump(res, f)
2026-08-03T06:18:45.6224204Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:18:45.6224599Z 
2026-08-03T06:18:45.6224938Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-08-03T06:18:45.6281174Z                     res = fixturedef.cached_result[0]
2026-08-03T06:18:45.6281454Z >                   pickle.dump(res, f)
2026-08-03T06:18:45.6282043Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:18:45.6282437Z 
2026-08-03T06:18:45.6282765Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

### 5. user_cpu_tests_linux (mpi4py, 3.13)

- **Job ID:** 91608141409
- **Started:** 2026-08-03T06:03:06Z
- **Completed:** 2026-08-03T06:19:05Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30788900193/job/91608141409)

#### Error Details

**Error 1:**
```
2026-08-03T06:19:03.4474709Z                     res = fixturedef.cached_result[0]
2026-08-03T06:19:03.4475162Z >                   pickle.dump(res, f)
2026-08-03T06:19:03.4475680Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:19:03.4476154Z 
2026-08-03T06:19:03.4476507Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-08-03T06:19:03.4544836Z                     res = fixturedef.cached_result[0]
2026-08-03T06:19:03.4545326Z >                   pickle.dump(res, f)
2026-08-03T06:19:03.4546141Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:19:03.4546828Z 
2026-08-03T06:19:03.4547416Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-08-03T06:19:03.4625404Z                     res = fixturedef.cached_result[0]
2026-08-03T06:19:03.4625698Z >                   pickle.dump(res, f)
2026-08-03T06:19:03.4626164Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:19:03.4626563Z 
2026-08-03T06:19:03.4626894Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-08-03T06:19:03.4685269Z                     res = fixturedef.cached_result[0]
2026-08-03T06:19:03.4685552Z >                   pickle.dump(res, f)
2026-08-03T06:19:03.4686024Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:19:03.4686415Z 
2026-08-03T06:19:03.4686750Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-08-03T06:19:03.4745101Z                     res = fixturedef.cached_result[0]
2026-08-03T06:19:03.4745384Z >                   pickle.dump(res, f)
2026-08-03T06:19:03.4745851Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-08-03T06:19:03.4746243Z 
2026-08-03T06:19:03.4746573Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

### 6. user_cpu_tests_linux (petsc, 3.10)

- **Job ID:** 91608141416
- **Started:** 2026-08-03T06:03:00Z
- **Completed:** 2026-08-03T06:04:03Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30788900193/job/91608141416)

No specific error messages extracted. Check job logs for details.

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
