# main 提交号对照（2026-12-18、2026-12-29 两次整理历史）

main 的提交历史整理过两次，提交号都跟着变了。下面各表右边一列都是现在 main 上的号（2026-12-29 起）。

- **2026-12-18**：去掉提交信息末尾的 Claude 署名行（25 个提交），把 3 个作者写成占位符的提交改回本人。每个提交的文件内容、时间、标题都没变（逐个核对过文件树哈希）。
- **2026-12-29**：一批文档、`scripts/setup_agent_a.py` 和它的测试 `tests/test_bridge.py` 的历史版本换成现在的措辞，去掉一份已经删除的文档；改完没有内容的 3 个提交不再保留，下面不列。
  其余 76 个提交的作者、时间、标题都没变；`src/`、`libraries/`、`machine.yaml`、评测规格和 `records/` 在每个提交里都和原来一样（逐对比过）。
  预先登记 `evals/t1_1212/prereg.md` 和 `evals/t1_1212/results/first_pass.md` 的历史版本都只差一行里的时区写法，数字和判定没变。

仓库文档、预先登记、运行记录里引用的旧提交号，按下面的表换成新的。整理前的历史在本机的本地标签里还在（没有推送）。

仓库里还引用了另一批没有推送过的提交号：12-13 起有一段时间在本地分支上提交，后来整理进 main 时去掉了一份不公开的本地文件，提交号因此又变过一次（例如 T1 冻结提交 `599e212`、协议提交 `1d1e6b0`；`records/grasps.jsonl` 和 T1 的结果文件里记的就是这些）。这些提交和 main 上对应提交的 `src/`、`libraries/`、`machine.yaml`、评测规格一样，对照见第三张表。本地分支 `eval-1212`、`merged-blobs` 没有整理，它们上面仍是最早的旧号（例如 `eval-1212` 停在 `caee0cb`）；`778d63a` 是 `merged-blobs` 分支的提交，不在 main 上。

## 12-18 到 12-29 之间的号 → 现在（只列仓库里引用过的）

| 12-18 到 12-29 的号 | 现在的号 | 哪里引用 |
|---|---|---|
| `bf9e36e` | `b8062c2` | T1 冻结提交在 main 上的对应 |
| `91a97ea` | `eb95443` | `docs/architecture-audit-20261218.md` 的代码版本 |
| `71bb24a` | `6cf6729` | `tests/test_tasklayer.py` 的注释 |
| `b9ac0bc` | `fc3b7d5` | `evals/results/keyword_keyword-v1_20261218_071234.json` 的 `git_commit`（结果文件不改） |

## 12-18 以前的号 → 现在

| 12-18 以前的号 | 现在的号 | 标题 |
|---|---|---|
| `55f9768` | `f957e29` | Add first-round design docs and the retasking core: skill contracts, safety gate, independent verifier, recipe executor, mock backend and a read-only adapter over project two |
| `bf64045` | `4d86385` | Add photo-based object registration, demo-derived grasp parameters, pose-dependent and force-limited grasps, and library entries for the cup, toner bottle and plush pendant |
| `675e026` | `c429361` | Add a data-driven grasp strategy rule library with per-grasp evidence records backfilled from run logs |
| `f60957a` | `2ec9609` | Add full-close grasp for soft objects, rival-aware per-region object matching, base-point verification for upright tall objects, and a camera re-alignment voice readout, with the night's run records |
| `050ab22` | `4ae7828` | Add the RUA task layer with an offline eval, a continuous pick-and-place queue that rests at park and rechecks the source, arm-unreadable gate refusals, pose-read reuse and pose-aware area checks, and move the park pose above the pad |
| `df08a52` | `c2bb211` | Add after-the-fact wrong-object marking for grasp records, restore the user's hand-placed park pose, and log the night's real queue runs |
| `5c268c0` | `17864c4` | Add wrist-camera alignment at grasp height for the upright bottle with a hand-placed reference capture, and hash-checked records for the git-ignored empty-table and reference photos so a swapped photo or changed park pose stops locating. |
| `3755581` | `3752a9f` | Add near-park recovery (rt capture park), a keep-last-command hold at port open, a raised vertical approach and observe-only wrist check for the upright bottle with its hand-placed reference record, and the 12-12 evaluation plan with the decisions made on it. |
| `1436aaa` | `7942a0e` | Add the evaluation trial runner with its analysis and pre-registration drafts, the joint-level bridge and workspace setup for the bare-agent group with an external-script runner, a follower-port lock, and the fixes from two independent reviews. |
| `caee0cb` | `b7d92c5` | Fix the fourth review's findings: per-trial bridge tokens that refuse commands from finished or foreign trials, interrupts during motion and gripper moves recorded as interruptions rather than faults, SIGTERM/SIGHUP forwarding, issued-command log rows, a stricter final-sweep rule, pad-check time excluded from machine time, and safer agent workspace setup. |
| `6076827` | `87dd4c1` | Judge an upright bottle against the stand camera's fitted vertical vanishing point so one at cell D is no longer read as lying, regenerate the T1 specs for three objects on cells B, C and D, and record the 12-12 cell checks, placement rules, speed choice and retaken empty start photo. |
| `de6743c` | `308f7e7` | Retake the empty pad photo after the chair behind the pad was moved, and log warm-up t02 with the stale-photo verification miss it exposed. |
| `be25171` | `d2014ce` | Photograph the placement pad from the park pose so the arm no longer detours to the start pose after each place, check the medbox there with project 2's pad finder against the scene library photo (rtlookpad), and fix the review's findings on the agent-A pad view pose, the registration prompt and the tests. |
| `4fbf11d` | `d7139f5` | Log the warm-up t02 rerun, the first real run with the pad photographed from park, and its grasp records. |
| `478007c` | `e393047` | Note that the unexplained 03:43 file revert on 12-12 was the user's Claude Code rewind. |
| `2e3217b` | `da8231a` | Log warm-up t01, a strict success with the D3 put-back found and re-placed in the final sweep, and its grasp records. |
| `a64002e` | `f49bb19` | Log warm-up t03, where the cup at cell D was missed twice and later placed upside down but passed by the verifier, and the evidence that upright objects fail at cell D. |
| `e78f67e` | `c059450` | Note in the warm-up t03 log that the user confirmed touching the cup, so its inversion was partly human-caused. |
| `da2c6c5` | `cdfa11e` | Allow copying files from the vendor package now that the user reports the vendor permits use and secondary development, with source headers, inventory entries and the firmware Wi-Fi credentials stripped. |
| `2fb750c` | `0e214ff` | Add experimental landing correction for upright cups and toner bottles with offline tests. |
| `37cb234` | `1f28a03` | Preserve the December 12 research log, private handoff and external review. |
| `a1fc741` | `de69fd5` | Restore demo and trial recording, reject unsupported slot teaching and skip incompatible pad views. |
| `10238f7` | `f98d948` | Mark the signal forwarding test child ready only after entering its interrupt handler scope. |
| `98426fd` | `152f658` | Apply the same readiness ordering to the SIGINT and parent exit tests. |
| `75f1378` | `2701cff` | Record seven D-cell compensation acceptance runs and control evidence |
| `efd53d9` | `0bcc456` | Verify single-item placements by default and require upright cups on the pad |
| `44a1d02` | `8b796d1` | Freeze T1 three-object ten-card protocol and pin calibration and runtime inputs |
| `d2b4bf0` | `b8062c2` | Record immutable T1 freeze commit before the first physical trial |
| `2899cad` | `c058309` | Archive first T1 ten-card run, scoring caveats and USB incident evidence index |
| `6169eae` | `d7cbeff` | Document t01 physical placement success and separate protocol adjudication |
| `6c5397c` | `ea33b14` | Replay T1 toner evidence offline and prepare RT-New pilot and remote checks |
| `e0b4ed6` | `d7a4a12` | Archive P0 gripper endpoint evidence and RT-New pilot status |
| `0095962` | `cb0cbab` | Reject demonstration traces that end on the selected closed interval |
| `8057cb1` | `d075257` | Archive isolated N02 travel review and paired N01 visual controls |
| `f5c18e7` | `47e1143` | Record N02 unloaded control and isolate contact simulation from motion |
| `2aadf5d` | `36a4a4e` | Compare paired N02 gripper traces offline without a prescribed object width |
| `c8c48ce` | `eb7c67a` | Check N02 gripper reference errors against twelve historical replays and record firmware probe limits |
| `fad36eb` | `c27aed0` | Rehearse an isolated empty gripper cycle and test N02 travel fault handling offline |
| `f279726` | `439f870` | Guard one supervised N02 empty gripper calibration and test the serial packet path |
| `6ba69aa` | `9073723` | Record the N02 first-step abort and allow one bounded observation window at startup |
| `9389cc9` | `d3cf169` | Record the second N02 startup abort and cumulative shoulder and elbow drift |
| `a7b08f6` | `da5033c` | Stage the empty N02 cycle at the original gripper cap and retain the previous arm targets |
| `cf0fd9c` | `b53b0f3` | Record the successful 2200 empty gripper cycle with directional feedback |
| `7c73c5e` | `bfca270` | Record N02 wood trial without bilateral contact and compare unloaded readings |
| `7a798b4` | `ba2fa53` | Record N02 wood trial at 2573 with object displacement and unverified hold |
| `533be77` | `a5db968` | Estimate lateral chopstick offset in open wrist hover frames |
| `dbcdd6d` | `4fd6706` | Record improved N02 wrist alignment and isolate the early stop at 2290 |
| `1643a48` | `cc408b4` | Recheck transient N02 gripper lag at a fixed target before advancing |
| `8518714` | `8554334` | Record two fixed-target rechecks and the N02 wood trial reaching 2573 |
| `9d85329` | `5511c2f` | Gate the supervised N02 extension on fresh progress at 2573 |
| `7c70ebe` | `800fcc0` | Record N02 trial at 2600 and reproduce grip release during simulated lift |
| `dd54cb9` | `8137b20` | Widen the gripper limit per object up to a user-set ceiling, add an in-place gripper open, and record the first eye-drop bottle grasp |
| `ec08a7c` | `027f3ae` | Record the eye-drop bottle runs at cell D, the shoulder fault and recovery, and the landing correction added for it |
| `fe9404b` | `11daa9d` | Record the corrected eye-drop bottle grasp at cell D and close the N01 supplement |
| `1813dab` | `3d92d89` | Find thin objects split into fragments or reduced to hairlines, restrict locate to the region bounds, and record the first chopstick grasp |
| `891eed0` | `44f3842` | Record checks of an external review summary and notes from Skydive, PyRUA-REAL, AA-Robotics, Narcissus and Robota-RSI |
| `f38110a` | `ab20b10` | Fix the CLAUDE.md citation for the A-group bypass rule: prereg 4.1 covers reading the repo only, bypassing ./nxb is not yet written down |

## 12-13 起本地提交 → 现在（运行记录、预先登记里引用的）

| 本地提交号 | main 上的提交号 | 标题 |
|---|---|---|
| `55f9768` | `f957e29` | Add first-round design docs and the retasking core: skill contracts, safety gate, independent verifier, recipe executor, mock backend and a read-only adapter over project two |
| `bf64045` | `4d86385` | Add photo-based object registration, demo-derived grasp parameters, pose-dependent and force-limited grasps, and library entries for the cup, toner bottle and plush pendant |
| `675e026` | `c429361` | Add a data-driven grasp strategy rule library with per-grasp evidence records backfilled from run logs |
| `f60957a` | `2ec9609` | Add full-close grasp for soft objects, rival-aware per-region object matching, base-point verification for upright tall objects, and a camera re-alignment voice readout, with the night's run records |
| `050ab22` | `4ae7828` | Add the RUA task layer with an offline eval, a continuous pick-and-place queue that rests at park and rechecks the source, arm-unreadable gate refusals, pose-read reuse and pose-aware area checks, and move the park pose above the pad |
| `df08a52` | `c2bb211` | Add after-the-fact wrong-object marking for grasp records, restore the user's hand-placed park pose, and log the night's real queue runs |
| `5c268c0` | `17864c4` | Add wrist-camera alignment at grasp height for the upright bottle with a hand-placed reference capture, and hash-checked records for the git-ignored empty-table and reference photos so a swapped photo or changed park pose stops locating. |
| `3755581` | `3752a9f` | Add near-park recovery (rt capture park), a keep-last-command hold at port open, a raised vertical approach and observe-only wrist check for the upright bottle with its hand-placed reference record, and the 12-12 evaluation plan with the decisions made on it. |
| `1436aaa` | `7942a0e` | Add the evaluation trial runner with its analysis and pre-registration drafts, the joint-level bridge and workspace setup for the bare-agent group with an external-script runner, a follower-port lock, and the fixes from two independent reviews. |
| `caee0cb` | `b7d92c5` | Fix the fourth review's findings: per-trial bridge tokens that refuse commands from finished or foreign trials, interrupts during motion and gripper moves recorded as interruptions rather than faults, SIGTERM/SIGHUP forwarding, issued-command log rows, a stricter final-sweep rule, pad-check time excluded from machine time, and safer agent workspace setup. |
| `6076827` | `87dd4c1` | Judge an upright bottle against the stand camera's fitted vertical vanishing point so one at cell D is no longer read as lying, regenerate the T1 specs for three objects on cells B, C and D, and record the 12-12 cell checks, placement rules, speed choice and retaken empty start photo. |
| `de6743c` | `308f7e7` | Retake the empty pad photo after the chair behind the pad was moved, and log warm-up t02 with the stale-photo verification miss it exposed. |
| `be25171` | `d2014ce` | Photograph the placement pad from the park pose so the arm no longer detours to the start pose after each place, check the medbox there with project 2's pad finder against the scene library photo (rtlookpad), and fix the review's findings on the agent-A pad view pose, the registration prompt and the tests. |
| `4fbf11d` | `d7139f5` | Log the warm-up t02 rerun, the first real run with the pad photographed from park, and its grasp records. |
| `478007c` | `e393047` | Note that the unexplained 03:43 file revert on 12-12 was the user's Claude Code rewind. |
| `2e3217b` | `da8231a` | Log warm-up t01, a strict success with the D3 put-back found and re-placed in the final sweep, and its grasp records. |
| `a64002e` | `f49bb19` | Log warm-up t03, where the cup at cell D was missed twice and later placed upside down but passed by the verifier, and the evidence that upright objects fail at cell D. |
| `e78f67e` | `c059450` | Note in the warm-up t03 log that the user confirmed touching the cup, so its inversion was partly human-caused. |
| `da2c6c5` | `cdfa11e` | Allow copying files from the vendor package now that the user reports the vendor permits use and secondary development, with source headers, inventory entries and the firmware Wi-Fi credentials stripped. |
| `2fb750c` | `0e214ff` | Add experimental landing correction for upright cups and toner bottles with offline tests. |
| `7ba1632` | `1f28a03` | Preserve the December 12 research log, private handoff and external review. |
| `617fc4b` | `de69fd5` | Restore demo and trial recording, reject unsupported slot teaching and skip incompatible pad views. |
| `92fbc43` | `f98d948` | Mark the signal forwarding test child ready only after entering its interrupt handler scope. |
| `3c56efb` | `152f658` | Apply the same readiness ordering to the SIGINT and parent exit tests. |
| `ac9464c` | `2701cff` | Record seven D-cell compensation acceptance runs and control evidence |
| `e11ccc3` | `0bcc456` | Verify single-item placements by default and require upright cups on the pad |
| `1d1e6b0` | `8b796d1` | Freeze T1 three-object ten-card protocol and pin calibration and runtime inputs |
| `599e212` | `b8062c2` | Record immutable T1 freeze commit before the first physical trial |
| `d1274fa` | `c058309` | Archive first T1 ten-card run, scoring caveats and USB incident evidence index |
| `2221bbb` | `d7cbeff` | Document t01 physical placement success and separate protocol adjudication |
| `c386887` | `ea33b14` | Replay T1 toner evidence offline and prepare RT-New pilot and remote checks |
| `423eee0` | `d7a4a12` | Archive P0 gripper endpoint evidence and RT-New pilot status |
| `a14152a` | `cb0cbab` | Reject demonstration traces that end on the selected closed interval |
| `d1d4aec` | `d075257` | Archive isolated N02 travel review and paired N01 visual controls |
| `79d5bf8` | `47e1143` | Record N02 unloaded control and isolate contact simulation from motion |
| `54932ba` | `36a4a4e` | Compare paired N02 gripper traces offline without a prescribed object width |
| `314ea0b` | `eb7c67a` | Check N02 gripper reference errors against twelve historical replays and record firmware probe limits |
| `75c3470` | `c27aed0` | Rehearse an isolated empty gripper cycle and test N02 travel fault handling offline |
| `8fc077d` | `439f870` | Guard one supervised N02 empty gripper calibration and test the serial packet path |
| `1b2eee2` | `9073723` | Record the N02 first-step abort and allow one bounded observation window at startup |
| `a983971` | `d3cf169` | Record the second N02 startup abort and cumulative shoulder and elbow drift |
| `5aa556f` | `da5033c` | Stage the empty N02 cycle at the original gripper cap and retain the previous arm targets |
| `b65a485` | `b53b0f3` | Record the successful 2200 empty gripper cycle with directional feedback |
| `834aeb9` | `bfca270` | Record N02 wood trial without bilateral contact and compare unloaded readings |
| `4ea1380` | `ba2fa53` | Record N02 wood trial at 2573 with object displacement and unverified hold |
| `00df190` | `a5db968` | Estimate lateral chopstick offset in open wrist hover frames |
| `2cd2156` | `4fd6706` | Record improved N02 wrist alignment and isolate the early stop at 2290 |
| `8bc5244` | `cc408b4` | Recheck transient N02 gripper lag at a fixed target before advancing |
| `20b2cf1` | `8554334` | Record two fixed-target rechecks and the N02 wood trial reaching 2573 |
| `77e5745` | `5511c2f` | Gate the supervised N02 extension on fresh progress at 2573 |
| `e77d39b` | `800fcc0` | Record N02 trial at 2600 and reproduce grip release during simulated lift |
| `babc1d1` | `8137b20` | Widen the gripper limit per object up to a user-set ceiling, add an in-place gripper open, and record the first eye-drop bottle grasp |
| `298106a` | `027f3ae` | Record the eye-drop bottle runs at cell D, the shoulder fault and recovery, and the landing correction added for it |
| `e33c80b` | `11daa9d` | Record the corrected eye-drop bottle grasp at cell D and close the N01 supplement |
| `0dc3c32` | `3d92d89` | Find thin objects split into fragments or reduced to hairlines, restrict locate to the region bounds, and record the first chopstick grasp |
