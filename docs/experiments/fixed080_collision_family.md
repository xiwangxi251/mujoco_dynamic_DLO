# Fixed 0.8 m collision family

`cable_x075_fixed080_collision_v1` contains seven separate scenario identities
derived from `cable_x075_sector_speed_v3`. It retains that family's static
placement, simple rigid initial yaw, motion magnitudes and distributions.
The cable is fixed at 0.8 m with 40 segments. Capsules at material-index gap 2
overlap structurally at this spacing; 38 explicit body exclusions remove those
contacts. Collisions between more distant, folded parts remain enabled.

Select it explicitly with `--workspace-scene-family
cable_x075_fixed080_collision_v1 --ordinary-family-curriculum`. The fast
training-episode curriculum maps all seven members to this family.
Existing family identities and their legacy collision model are unchanged.

Initial complex shapes and replay use the separately recorded
`replay_src_shape_fixed080_collision_v1.npz`, not the nominal legacy bank.
The archived 50-entry bank has format 2, uniform 40-node topology, 751 frames
per entry and 0.02 s cadence. The reader accepts this fixed-topology format
while retaining cross-robot material-node name checks; it rejects mixed-length
banks. The environment rejects a collision-model or length mismatch.

The original bank and its generation manifest are retained as external run
resources; training launch manifests must record their SHA256 and location.
Controllers, rewards, success logic and PPO settings are separate from this
scenario-family migration.
