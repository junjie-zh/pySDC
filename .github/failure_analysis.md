# Automated Test Failure Analysis

**Generated:** 2026-07-27T06:25:38.103039+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/30241765674

## Summary

- Total Jobs: 30
- Failed Jobs: 5

## Failed Jobs

### 1. project_cpu_tests_linux (RayleighBenard)

- **Job ID:** 89900323445
- **Started:** 2026-07-27T06:08:26Z
- **Completed:** 2026-07-27T06:09:13Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30241765674/job/89900323445)

No specific error messages extracted. Check job logs for details.

### 2. user_firedrake_tests

- **Job ID:** 89900323459
- **Started:** 2026-07-27T06:08:26Z
- **Completed:** 2026-07-27T06:16:02Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30241765674/job/89900323459)

#### Error Details

**Error 1:**
```
2026-07-27T06:09:54.6741889Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-07-27T06:09:54.6742964Z 
2026-07-27T06:09:58.1611607Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-07-27T06:09:58.1863905Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-07-27T06:09:58.1972235Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-07-27T06:12:45.2878955Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-07-27T06:12:49.4454352Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-27T06:12:49.5101923Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-27T06:12:49.5407130Z ../../
```

**Error 3:**
```
2026-07-27T06:12:49.4454352Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-07-27T06:12:49.5101923Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-27T06:12:49.5407130Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-27T06:12:49.5699484Z ../../../../reposi
```

**Error 4:**
```
2026-07-27T06:12:49.5101923Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-07-27T06:12:49.5407130Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-27T06:12:49.5699484Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-27T06:12:49.6014687Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-07-27T06:12:49.5407130Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-07-27T06:12:49.5699484Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-07-27T06:12:49.6014687Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-07-27T06:12:49.6324584Z ../../../../repositories/py
```

### 3. project_cpu_tests_linux (parallelSDC_reloaded)

- **Job ID:** 89900323489
- **Started:** 2026-07-27T06:08:26Z
- **Completed:** 2026-07-27T06:09:20Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30241765674/job/89900323489)

No specific error messages extracted. Check job logs for details.

### 4. user_cpu_tests_linux (mpi4py, 3.10)

- **Job ID:** 89900323533
- **Started:** 2026-07-27T06:08:26Z
- **Completed:** 2026-07-27T06:25:20Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30241765674/job/89900323533)

#### Error Details

**Error 1:**
```
2026-07-27T06:25:17.8931187Z                     res = fixturedef.cached_result[0]
2026-07-27T06:25:17.8931469Z >                   pickle.dump(res, f)
2026-07-27T06:25:17.8931952Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-27T06:25:17.8932366Z 
2026-07-27T06:25:17.8932704Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-07-27T06:25:17.9003367Z                     res = fixturedef.cached_result[0]
2026-07-27T06:25:17.9003654Z >                   pickle.dump(res, f)
2026-07-27T06:25:17.9004133Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-27T06:25:17.9004546Z 
2026-07-27T06:25:17.9005106Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-07-27T06:25:17.9072953Z                     res = fixturedef.cached_result[0]
2026-07-27T06:25:17.9073242Z >                   pickle.dump(res, f)
2026-07-27T06:25:17.9073727Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-27T06:25:17.9074130Z 
2026-07-27T06:25:17.9074462Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-07-27T06:25:17.9132363Z                     res = fixturedef.cached_result[0]
2026-07-27T06:25:17.9132769Z >                   pickle.dump(res, f)
2026-07-27T06:25:17.9133246Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-27T06:25:17.9133649Z 
2026-07-27T06:25:17.9133982Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-07-27T06:25:17.9192058Z                     res = fixturedef.cached_result[0]
2026-07-27T06:25:17.9192341Z >                   pickle.dump(res, f)
2026-07-27T06:25:17.9192817Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-07-27T06:25:17.9193217Z 
2026-07-27T06:25:17.9193553Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

### 5. user_cpu_tests_linux (petsc, 3.10)

- **Job ID:** 89900323552
- **Started:** 2026-07-27T06:08:26Z
- **Completed:** 2026-07-27T06:09:19Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/30241765674/job/89900323552)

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
