# Automated Test Failure Analysis

**Generated:** 2026-06-29T06:45:09.533704+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/28353240764

## Summary

- Total Jobs: 30
- Failed Jobs: 4

## Failed Jobs

### 1. user_firedrake_tests

- **Job ID:** 83990312530
- **Started:** 2026-06-29T06:33:02Z
- **Completed:** 2026-06-29T06:40:26Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28353240764/job/83990312530)

#### Error Details

**Error 1:**
```
2026-06-29T06:34:29.8807297Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-06-29T06:34:29.8807803Z 
2026-06-29T06:34:33.2604946Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-06-29T06:34:33.2831876Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-06-29T06:34:33.2924711Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-06-29T06:37:14.5014968Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-06-29T06:37:16.7468249Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-06-29T06:37:16.8108798Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-29T06:37:16.8374434Z ../../
```

**Error 3:**
```
2026-06-29T06:37:16.7468249Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-06-29T06:37:16.8108798Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-29T06:37:16.8374434Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-29T06:37:16.8639062Z ../../../../reposi
```

**Error 4:**
```
2026-06-29T06:37:16.8108798Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-29T06:37:16.8374434Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-29T06:37:16.8639062Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-06-29T06:37:16.8917772Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-06-29T06:37:16.8374434Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-29T06:37:16.8639062Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-06-29T06:37:16.8917772Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-06-29T06:37:16.9199816Z ../../../../repositories/py
```

### 2. user_cpu_tests_linux (mpi4py, 3.12)

- **Job ID:** 83990312715
- **Started:** 2026-06-29T06:33:01Z
- **Completed:** 2026-06-29T06:43:20Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28353240764/job/83990312715)

#### Error Details

**Error 1:**
```
2026-06-29T06:43:16.9522198Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:16.9522555Z >                   pickle.dump(res, f)
2026-06-29T06:43:16.9523141Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:16.9523639Z 
2026-06-29T06:43:16.9524060Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-06-29T06:43:16.9597152Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:16.9597539Z >                   pickle.dump(res, f)
2026-06-29T06:43:16.9598171Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:16.9598701Z 
2026-06-29T06:43:16.9599164Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-06-29T06:43:16.9682788Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:16.9683111Z >                   pickle.dump(res, f)
2026-06-29T06:43:16.9683658Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:16.9684112Z 
2026-06-29T06:43:16.9684495Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-06-29T06:43:16.9737186Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:16.9737408Z >                   pickle.dump(res, f)
2026-06-29T06:43:16.9737770Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:16.9738079Z 
2026-06-29T06:43:16.9738461Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-06-29T06:43:16.9783014Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:16.9783235Z >                   pickle.dump(res, f)
2026-06-29T06:43:16.9783589Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:16.9783878Z 
2026-06-29T06:43:16.9784132Z ../../../micromamba/envs/pySDC/lib/python3.12/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

### 3. user_cpu_tests_linux (mpi4py, 3.11)

- **Job ID:** 83990312719
- **Started:** 2026-06-29T06:33:01Z
- **Completed:** 2026-06-29T06:44:54Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28353240764/job/83990312719)

#### Error Details

**Error 1:**
```
2026-06-29T06:44:50.3016606Z                     res = fixturedef.cached_result[0]
2026-06-29T06:44:50.3017285Z >                   pickle.dump(res, f)
2026-06-29T06:44:50.3018125Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:44:50.3018848Z 
2026-06-29T06:44:50.3019442Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-06-29T06:44:50.3090948Z                     res = fixturedef.cached_result[0]
2026-06-29T06:44:50.3091442Z >                   pickle.dump(res, f)
2026-06-29T06:44:50.3092281Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:44:50.3092995Z 
2026-06-29T06:44:50.3093582Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-06-29T06:44:50.3163899Z                     res = fixturedef.cached_result[0]
2026-06-29T06:44:50.3164201Z >                   pickle.dump(res, f)
2026-06-29T06:44:50.3164682Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:44:50.3165098Z 
2026-06-29T06:44:50.3165438Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-06-29T06:44:50.3224502Z                     res = fixturedef.cached_result[0]
2026-06-29T06:44:50.3224787Z >                   pickle.dump(res, f)
2026-06-29T06:44:50.3225276Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:44:50.3225824Z 
2026-06-29T06:44:50.3226160Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-06-29T06:44:50.3285551Z                     res = fixturedef.cached_result[0]
2026-06-29T06:44:50.3285840Z >                   pickle.dump(res, f)
2026-06-29T06:44:50.3286318Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:44:50.3286728Z 
2026-06-29T06:44:50.3287274Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

### 4. user_cpu_tests_linux (mpi4py, 3.13)

- **Job ID:** 83990312720
- **Started:** 2026-06-29T06:33:01Z
- **Completed:** 2026-06-29T06:43:46Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/28353240764/job/83990312720)

#### Error Details

**Error 1:**
```
2026-06-29T06:43:44.1130075Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:44.1130536Z >                   pickle.dump(res, f)
2026-06-29T06:43:44.1131267Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:44.1131895Z 
2026-06-29T06:43:44.1132436Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-06-29T06:43:44.1200581Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:44.1201066Z >                   pickle.dump(res, f)
2026-06-29T06:43:44.1201816Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:44.1202333Z 
2026-06-29T06:43:44.1202663Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-06-29T06:43:44.1272535Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:44.1272817Z >                   pickle.dump(res, f)
2026-06-29T06:43:44.1273282Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:44.1273660Z 
2026-06-29T06:43:44.1273985Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-06-29T06:43:44.1329403Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:44.1329783Z >                   pickle.dump(res, f)
2026-06-29T06:43:44.1330248Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:44.1330624Z 
2026-06-29T06:43:44.1330949Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-06-29T06:43:44.1386885Z                     res = fixturedef.cached_result[0]
2026-06-29T06:43:44.1387170Z >                   pickle.dump(res, f)
2026-06-29T06:43:44.1387628Z E                   AttributeError: Can't get local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-29T06:43:44.1388016Z 
2026-06-29T06:43:44.1388337Z ../../../micromamba/envs/pySDC/lib/python3.13/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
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
