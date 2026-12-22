# AGENTS.md

Read `docs/experiments.md` before you change the model or run a test.

## Rules

- Write the plan and the decision rule in `docs/experiments.md` before each test. Add the result there after it.
- Use a test field one time. These fields are used and retired: `test_cen`, `test_pole`, `test_dense`, `test_sparse`, the 240 asteroid plates in `spike/inputs/asteroids_round_three.json`, `sealed_confirm_a_bamberg` (Phase 3 Confirmation A), the 450 near-ecliptic plates in `spike/inputs/confirm_b_plates.json` (Phase 3 Confirmation B), and the Hamburg `110/111` fields in `spike/inputs/confirm_c_hamburg_fields.json` (Phase 3 Confirmation C).
- Choose settings and limits on `development`, `dev_expanded` (in `spike/inputs/round0_partitions.json`), and Track 1 cross-archive dev archives `106` (Hamburg AG) and `102` (Hamburg Grosser Schmidt) only. Keep `301` (Tartu) and `401` (Tautenburg) strictly sealed and untouched for single-use confirmation.
- Add a dated line to the decision log for each decision.
- Keep plate data in `spike/data/`, which Git ignores. Put large data on the data disk of the server.
- Do not write that the model found the Cen X-4 eruption. It did not, and no astronomer has confirmed the find.
- Check prose with `npx -y slopless <file>.md` before a commit.
