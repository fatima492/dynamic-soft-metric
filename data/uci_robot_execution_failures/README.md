# UCI Robot Execution Failures dataset

Real force/torque recordings from a physical assembly (pick-and-place) robot,
used for the real-world case study in the paper.

* **Source:** UCI Machine Learning Repository, "Robot Execution Failures".
* **Creators:** L. Seabra Lopes and L. M. Camarinha-Matos.
* **Redistributed mirror used here:**
  https://github.com/MaxBenChrist/robot-failure-dataset
* **Files:** `lp1..lp5.data.txt`, one per learning problem (LP):
  * LP1 -- failures in approach to grasp position
  * LP2 -- failures in transfer of a part
  * LP3 -- position of part after a transfer failure
  * LP4 -- failures in approach to ungrasp position
  * LP5 -- failures in motion with part

## Format

Each trace begins with a class-label line (e.g. `normal`, `collision`,
`fr_collision`, `obstruction`, `ok`, `bottom_collision`, ...), followed by
15 lines of 6 tab-separated integers: the force/torque readings
`Fx Fy Fz Tx Ty Tz` sampled at regular intervals after failure detection.

In the case study, classes in `{normal, ok}` are treated as the nominal class
and all other labels as failures.

## Citation

> Camarinha-Matos, L. M., Seabra Lopes, L., and Barata, J. (1996).
> Integration and learning in supervision of flexible assembly systems.
> *IEEE Transactions on Robotics and Automation*, 12(2), 202-219.

Please cite the original creators and the UCI Machine Learning Repository when
using this dataset. The dataset retains its original licensing terms; the MIT
license in the repository root applies only to the source code.
