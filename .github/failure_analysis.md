# Automated Test Failure Analysis

**Generated:** 2026-06-08T09:31:03.262337+00:00
**Workflow Run:** https://github.com/junjie-zh/pySDC/actions/runs/27127885660

## Summary

- Total Jobs: 30
- Failed Jobs: 3

## Failed Jobs

### 1. user_firedrake_tests

- **Job ID:** 80061098310
- **Started:** 2026-06-08T09:18:39Z
- **Completed:** 2026-06-08T09:25:49Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/27127885660/job/80061098310)

#### Error Details

**Error 1:**
```
2026-06-08T09:20:05.6034745Z collecting ... collected 4194 items / 4157 deselected / 37 selected
2026-06-08T09:20:05.6035339Z 
2026-06-08T09:20:08.8899881Z ../../../../repositories/pySDC/pySDC/tests/test_convergence_controllers/test_polynomial_error.py::test_polynomial_error_firedrake FAILED [  2%]
2026-06-08T09:20:08.9122300Z ../../../../repositories/pySDC/pySDC/tests/test_datatypes/test_firedrake_mesh.py::test_addition PASSED [  5%]
2026-06-08T09:20:08.9213109Z ../../../../repositories/pySDC/p
```

**Error 2:**
```
2026-06-08T09:22:43.9330813Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-1] PASSED [ 70%]
2026-06-08T09:22:45.9842992Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-06-08T09:22:46.0422517Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-08T09:22:46.0646422Z ../../
```

**Error 3:**
```
2026-06-08T09:22:45.9842992Z ../../../../repositories/pySDC/pySDC/tests/test_helpers/test_gusto_coupling.py::test_pySDC_integrator_MSSDC[False-4] PASSED [ 72%]
2026-06-08T09:22:46.0422517Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-08T09:22:46.0646422Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-08T09:22:46.0866710Z ../../../../reposi
```

**Error 4:**
```
2026-06-08T09:22:46.0422517Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[0] FAILED [ 75%]
2026-06-08T09:22:46.0646422Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-08T09:22:46.0866710Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-06-08T09:22:46.1101430Z ../../../../repositories/pySDC/pySDC/tests
```

**Error 5:**
```
2026-06-08T09:22:46.0646422Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_solve_system[3.14] FAILED [ 78%]
2026-06-08T09:22:46.0866710Z ../../../../repositories/pySDC/pySDC/tests/test_problems/test_heat_firedrake.py::test_eval_f FAILED [ 81%]
2026-06-08T09:22:46.1101430Z ../../../../repositories/pySDC/pySDC/tests/test_transfer_classes/test_firedrake_transfer.py::test_Firedrake_transfer FAILED [ 83%]
2026-06-08T09:22:46.1336866Z ../../../../repositories/py
```

### 2. project_cpu_tests_linux (parallelSDC_reloaded)

- **Job ID:** 80061098518
- **Started:** 2026-06-08T09:18:38Z
- **Completed:** 2026-06-08T09:19:25Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/27127885660/job/80061098518)

No specific error messages extracted. Check job logs for details.

### 3. user_cpu_tests_linux (pytorch, 3.12)

- **Job ID:** 80061098708
- **Started:** 2026-06-08T09:18:38Z
- **Completed:** 2026-06-08T09:19:33Z
- **Logs:** [View Job Logs](https://github.com/junjie-zh/pySDC/actions/runs/27127885660/job/80061098708)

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
