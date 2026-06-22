# Automated Test Failure Analysis

**Generated:** 2026-06-22T07:01:12.012996+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/27934782125

## Summary

- Total Jobs: 30
- Failed Jobs: 3

## Failed Jobs

### 1. user_firedrake_tests

- **Job ID:** 82653925693
- **Started:** 2026-06-22T06:47:56Z
- **Completed:** 2026-06-22T06:55:07Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/27934782125/job/82653925693)

#### Error Details

**Error 1:**
```
2026-06-22T06:49:20.6611588Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-06-22T06:49:20.6612278Z 
2026-06-22T06:49:23.9369037Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-06-22T06:49:23.9594137Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-06-22T06:49:23.9686232Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-06-22T06:52:00.6343583Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-06-22T06:52:02.7078046Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-06-22T06:52:02.7691997Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-22T06:52:02.7916315Z ../../
```

**Error 3:**
```
2026-06-22T06:52:02.7078046Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-06-22T06:52:02.7691997Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-22T06:52:02.7916315Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-22T06:52:02.8133577Z ../../../../reposi
```

**Error 4:**
```
2026-06-22T06:52:02.7691997Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-22T06:52:02.7916315Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-22T06:52:02.8133577Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-06-22T06:52:02.8366497Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-06-22T06:52:02.7916315Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-22T06:52:02.8133577Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-06-22T06:52:02.8366497Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-06-22T06:52:02.8599180Z ../../../../repositories/py
```

### 2. user_cpu_tests_linux (mpi4py, 3.10)

- **Job ID:** 82653925776
- **Started:** 2026-06-22T06:47:56Z
- **Completed:** 2026-06-22T06:59:16Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/27934782125/job/82653925776)

#### Error Details

**Error 1:**
```
2026-06-22T06:59:13.3581991Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:13.3582281Z >                   pickle.dump(res, f)
2026-06-22T06:59:13.3582774Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:13.3583181Z 
2026-06-22T06:59:13.3583524Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-06-22T06:59:13.3646332Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:13.3646635Z >                   pickle.dump(res, f)
2026-06-22T06:59:13.3647126Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:13.3647537Z 
2026-06-22T06:59:13.3647872Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-06-22T06:59:13.3719579Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:13.3719870Z >                   pickle.dump(res, f)
2026-06-22T06:59:13.3720361Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:13.3720771Z 
2026-06-22T06:59:13.3721389Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-06-22T06:59:13.3780071Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:13.3780362Z >                   pickle.dump(res, f)
2026-06-22T06:59:13.3780848Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:13.3781370Z 
2026-06-22T06:59:13.3781703Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-06-22T06:59:13.3841136Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:13.3841428Z >                   pickle.dump(res, f)
2026-06-22T06:59:13.3841912Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:13.3842331Z 
2026-06-22T06:59:13.3842668Z ../../../micromamba/envs/pySDC/lib/python3.10/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

### 3. user_cpu_tests_linux (mpi4py, 3.11)

- **Job ID:** 82653925901
- **Started:** 2026-06-22T06:47:56Z
- **Completed:** 2026-06-22T06:59:48Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/27934782125/job/82653925901)

#### Error Details

**Error 1:**
```
2026-06-22T06:59:46.5703329Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:46.5703622Z >                   pickle.dump(res, f)
2026-06-22T06:59:46.5704111Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:46.5704528Z 
2026-06-22T06:59:46.5704872Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 2:**
```
2026-06-22T06:59:46.5769932Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:46.5770605Z >                   pickle.dump(res, f)
2026-06-22T06:59:46.5771100Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:46.5771523Z 
2026-06-22T06:59:46.5771864Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 3:**
```
2026-06-22T06:59:46.5841826Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:46.5842118Z >                   pickle.dump(res, f)
2026-06-22T06:59:46.5842598Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:46.5843007Z 
2026-06-22T06:59:46.5843340Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 4:**
```
2026-06-22T06:59:46.5902369Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:46.5902657Z >                   pickle.dump(res, f)
2026-06-22T06:59:46.5903143Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:46.5903552Z 
2026-06-22T06:59:46.5903888Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
```

**Error 5:**
```
2026-06-22T06:59:46.5963426Z                     res = fixturedef.cached_result[0]
2026-06-22T06:59:46.5963714Z >                   pickle.dump(res, f)
2026-06-22T06:59:46.5964204Z E                   AttributeError: Can't pickle local object '_BaseExitStack._create_cb_wrapper.<locals>._exit_wrapper'
2026-06-22T06:59:46.5964618Z 
2026-06-22T06:59:46.5965086Z ../../../micromamba/envs/pySDC/lib/python3.11/site-packages/pytest_isolate_mpi/_fixturecache.py:34: AttributeError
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
