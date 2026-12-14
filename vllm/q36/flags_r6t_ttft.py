# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

ADMIT_FWD = define(
    "VLLM_Q36_R6T_ADMIT_FWD",
    "VLLM_Q36_LATE_ADMIT (vllm/q36/host_runtime/late_sched.py LateAdmit): a mixed step's launch time (launch_mixed, "
    "which sets how long before the in-flight step's end the hold must stop) is measured from schedule() to the "
    "start of the forward's enqueue (model_runner.execute_model, right before the first piecewise graph / eager "
    "layer) instead of to the end of execute_model. From the forward on the host enqueues ~10 layer graphs and the "
    "eager attention between them (~0.4-0.5 ms) while the GPU runs them (>= 6 ms at the C192 shape), so the GPU "
    "never waits for that part; the old measure made every hold stop that much earlier and every arrival in that "
    "window wait one more step. Scheduling only (the hold's deadline): the same requests reach the same scheduler, "
    "the same kernels run on the same inputs. TP1 only (the forward-start time is recorded in the engine process; "
    "with a multiprocess executor it is absent and the old measure is used)",
)
