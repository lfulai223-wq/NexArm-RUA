# main 提交号对照（2026-12-18 改写历史）

2026-12-18 改写了 main 的提交历史，只做了两件事：去掉提交信息末尾的 Claude 署名行（25 个提交），把 3 个作者写成占位符的提交改回本人。每个提交的文件内容、时间、标题都没变（逐个核对过文件树哈希）。所以所有提交号都变了。

仓库文档、预先登记、运行记录里引用的旧提交号，按下表换成新的。旧历史在本人电脑上的本地标签 `pre-rewrite-20261218` 里还在（没有推送）。仓库里还引用了另一批不在 GitHub 上的提交号：12-13 起有一段时间在本地分支上提交，后来整理进 main 时去掉了一份不公开的本地文件，提交号因此又变过一次（例如 T1 冻结提交 `599e212`、协议提交 `1d1e6b0`；`records/grasps.jsonl` 和 T1 的结果文件里记的就是这些）。这些提交和 main 上对应提交的代码、库、配置完全一样（逐个比过，只差那份文件），对照见第二张表。本地分支 `eval-1212`、`merged-blobs` 没改写，它们和 main 共有的早期提交在这两个分支上仍是旧号（例如 `eval-1212` 停在旧的 `caee0cb`）；`778d63a` 是 `merged-blobs` 分支的提交，不在 main 上。

## main 改写前后

| 旧提交号 | 新提交号 | 标题 |
|---|---|---|
| `55f9768` | `ffef37c` | Add first-round design docs and the retasking core: skill contracts, safety gate, independent verifier, recipe executor, mock backend and a read-only adapter over project two |
| `bf64045` | `5e49cd4` | Add photo-based object registration, demo-derived grasp parameters, pose-dependent and force-limited grasps, and library entries for the cup, toner bottle and plush pendant |
| `675e026` | `418f929` | Add a data-driven grasp strategy rule library with per-grasp evidence records backfilled from run logs |
| `f60957a` | `a2d03e8` | Add full-close grasp for soft objects, rival-aware per-region object matching, base-point verification for upright tall objects, and a camera re-alignment voice readout, with the night's run records |
| `050ab22` | `2400f50` | Add the RUA task layer with an offline eval, a continuous pick-and-place queue that rests at park and rechecks the source, arm-unreadable gate refusals, pose-read reuse and pose-aware area checks, and move the park pose above the pad |
| `df08a52` | `34d7379` | Add after-the-fact wrong-object marking for grasp records, restore the user's hand-placed park pose, and log the night's real queue runs |
| `5c268c0` | `32bdccd` | Add wrist-camera alignment at grasp height for the upright bottle with a hand-placed reference capture, and hash-checked records for the git-ignored empty-table and reference photos so a swapped photo or changed park pose stops locating. |
| `3755581` | `ac2d844` | Add near-park recovery (rt capture park), a keep-last-command hold at port open, a raised vertical approach and observe-only wrist check for the upright bottle with its hand-placed reference record, and the 12-12 evaluation plan with the decisions made on it. |
| `1436aaa` | `6e3ebe1` | Add the evaluation trial runner with its analysis and pre-registration drafts, the joint-level bridge and workspace setup for the bare-agent group with an external-script runner, a follower-port lock, and the fixes from two independent reviews. |
| `caee0cb` | `66f3aad` | Fix the fourth review's findings: per-trial bridge tokens that refuse commands from finished or foreign trials, interrupts during motion and gripper moves recorded as interruptions rather than faults, SIGTERM/SIGHUP forwarding, issued-command log rows, a stricter final-sweep rule, pad-check time excluded from machine time, and safer agent workspace setup. |
| `6076827` | `818e68b` | Judge an upright bottle against the stand camera's fitted vertical vanishing point so one at cell D is no longer read as lying, regenerate the T1 specs for three objects on cells B, C and D, and record the 12-12 cell checks, placement rules, speed choice and retaken empty start photo. |
| `de6743c` | `e36794e` | Retake the empty pad photo after the chair behind the pad was moved, and log warm-up t02 with the stale-photo verification miss it exposed. |
| `be25171` | `e30b30a` | Photograph the placement pad from the park pose so the arm no longer detours to the start pose after each place, check the medbox there with project 2's pad finder against the scene library photo (rtlookpad), and fix the review's findings on the agent-A pad view pose, the registration prompt and the tests. |
| `4fbf11d` | `37ce57b` | Log the warm-up t02 rerun, the first real run with the pad photographed from park, and its grasp records. |
| `478007c` | `c260191` | Note that the unexplained 03:43 file revert on 12-12 was the user's Claude Code rewind. |
| `2e3217b` | `cc7f337` | Log warm-up t01, a strict success with the D3 put-back found and re-placed in the final sweep, and its grasp records. |
| `a64002e` | `ba6f615` | Log warm-up t03, where the cup at cell D was missed twice and later placed upside down but passed by the verifier, and the evidence that upright objects fail at cell D. |
| `e78f67e` | `71a927f` | Note in the warm-up t03 log that the user confirmed touching the cup, so its inversion was partly human-caused. |
| `da2c6c5` | `8c56e19` | Allow copying files from the vendor package now that the user reports the vendor permits use and secondary development, with source headers, inventory entries and the firmware Wi-Fi credentials stripped. |
| `cff5b38` | `73bd5a1` | Record that the arm stays in the UK while the user decides whether to take the desktop. |
| `2fb750c` | `db11179` | Add experimental landing correction for upright cups and toner bottles with offline tests. |
| `37cb234` | `10b8edf` | Preserve the December 12 research log, private handoff and external review. |
| `a1fc741` | `b0c14b9` | Restore demo and trial recording, reject unsupported slot teaching and skip incompatible pad views. |
| `10238f7` | `d58b992` | Mark the signal forwarding test child ready only after entering its interrupt handler scope. |
| `98426fd` | `b3f1241` | Apply the same readiness ordering to the SIGINT and parent exit tests. |
| `75f1378` | `2bed4bd` | Record seven D-cell compensation acceptance runs and control evidence |
| `efd53d9` | `a07a5c8` | Verify single-item placements by default and require upright cups on the pad |
| `44a1d02` | `131724a` | Freeze T1 three-object ten-card protocol and pin calibration and runtime inputs |
| `d2b4bf0` | `bf9e36e` | Record immutable T1 freeze commit before the first physical trial |
| `2899cad` | `74c19a9` | Archive first T1 ten-card run, scoring caveats and USB incident evidence index |
| `6169eae` | `097ec72` | Document t01 physical placement success and separate protocol adjudication |
| `6c5397c` | `e53c192` | Replay T1 toner evidence offline and prepare RT-New pilot and remote checks |
| `e0b4ed6` | `f1f6b81` | Archive P0 gripper endpoint evidence and RT-New pilot status |
| `0095962` | `5c462c8` | Reject demonstration traces that end on the selected closed interval |
| `8057cb1` | `f45bce8` | Archive isolated N02 travel review and paired N01 visual controls |
| `f5c18e7` | `524e537` | Record N02 unloaded control and isolate contact simulation from motion |
| `2aadf5d` | `1d2c67d` | Compare paired N02 gripper traces offline without a prescribed object width |
| `c8c48ce` | `0c08822` | Check N02 gripper reference errors against twelve historical replays and record firmware probe limits |
| `fad36eb` | `882f1f6` | Rehearse an isolated empty gripper cycle and test N02 travel fault handling offline |
| `f279726` | `9858b68` | Guard one supervised N02 empty gripper calibration and test the serial packet path |
| `6ba69aa` | `8a44816` | Record the N02 first-step abort and allow one bounded observation window at startup |
| `9389cc9` | `ceed866` | Record the second N02 startup abort and cumulative shoulder and elbow drift |
| `a7b08f6` | `23a55f3` | Stage the empty N02 cycle at the original gripper cap and retain the previous arm targets |
| `cf0fd9c` | `6ce8ba1` | Record the successful 2200 empty gripper cycle with directional feedback |
| `7c73c5e` | `acab8d5` | Record N02 wood trial without bilateral contact and compare unloaded readings |
| `7a798b4` | `06fc08c` | Record N02 wood trial at 2573 with object displacement and unverified hold |
| `533be77` | `3056bf8` | Estimate lateral chopstick offset in open wrist hover frames |
| `dbcdd6d` | `46bdb45` | Record improved N02 wrist alignment and isolate the early stop at 2290 |
| `1643a48` | `b1db220` | Recheck transient N02 gripper lag at a fixed target before advancing |
| `8518714` | `6383386` | Record two fixed-target rechecks and the N02 wood trial reaching 2573 |
| `9d85329` | `65ea176` | Gate the supervised N02 extension on fresh progress at 2573 |
| `7c70ebe` | `b88a841` | Record N02 trial at 2600 and reproduce grip release during simulated lift |
| `dd54cb9` | `137816f` | Widen the gripper limit per object up to a user-set ceiling, add an in-place gripper open, and record the first eye-drop bottle grasp |
| `ec08a7c` | `9ca031d` | Record the eye-drop bottle runs at cell D, the shoulder fault and recovery, and the landing correction added for it |
| `fe9404b` | `b144148` | Record the corrected eye-drop bottle grasp at cell D and close the N01 supplement |
| `1813dab` | `25c6747` | Find thin objects split into fragments or reduced to hairlines, restrict locate to the region bounds, and record the first chopstick grasp |
| `891eed0` | `12446d8` | Record checks of an external review summary and notes from Skydive, PyRUA-REAL, AA-Robotics, Narcissus and Robota-RSI |
| `f38110a` | `baedd5e` | Fix the CLAUDE.md citation for the A-group bypass rule: prereg 4.1 covers reading the repo only, bypassing ./nxb is not yet written down |

## 12-13 起本地提交 → main（运行记录、预先登记里引用的）

| 本地提交号 | main 上的提交号 | 标题 |
|---|---|---|
| `55f9768` | `ffef37c` | Add first-round design docs and the retasking core: skill contracts, safety gate, independent verifier, recipe executor, mock backend and a read-only adapter over project two |
| `bf64045` | `5e49cd4` | Add photo-based object registration, demo-derived grasp parameters, pose-dependent and force-limited grasps, and library entries for the cup, toner bottle and plush pendant |
| `675e026` | `418f929` | Add a data-driven grasp strategy rule library with per-grasp evidence records backfilled from run logs |
| `f60957a` | `a2d03e8` | Add full-close grasp for soft objects, rival-aware per-region object matching, base-point verification for upright tall objects, and a camera re-alignment voice readout, with the night's run records |
| `050ab22` | `2400f50` | Add the RUA task layer with an offline eval, a continuous pick-and-place queue that rests at park and rechecks the source, arm-unreadable gate refusals, pose-read reuse and pose-aware area checks, and move the park pose above the pad |
| `df08a52` | `34d7379` | Add after-the-fact wrong-object marking for grasp records, restore the user's hand-placed park pose, and log the night's real queue runs |
| `5c268c0` | `32bdccd` | Add wrist-camera alignment at grasp height for the upright bottle with a hand-placed reference capture, and hash-checked records for the git-ignored empty-table and reference photos so a swapped photo or changed park pose stops locating. |
| `3755581` | `ac2d844` | Add near-park recovery (rt capture park), a keep-last-command hold at port open, a raised vertical approach and observe-only wrist check for the upright bottle with its hand-placed reference record, and the 12-12 evaluation plan with the decisions made on it. |
| `1436aaa` | `6e3ebe1` | Add the evaluation trial runner with its analysis and pre-registration drafts, the joint-level bridge and workspace setup for the bare-agent group with an external-script runner, a follower-port lock, and the fixes from two independent reviews. |
| `caee0cb` | `66f3aad` | Fix the fourth review's findings: per-trial bridge tokens that refuse commands from finished or foreign trials, interrupts during motion and gripper moves recorded as interruptions rather than faults, SIGTERM/SIGHUP forwarding, issued-command log rows, a stricter final-sweep rule, pad-check time excluded from machine time, and safer agent workspace setup. |
| `6076827` | `818e68b` | Judge an upright bottle against the stand camera's fitted vertical vanishing point so one at cell D is no longer read as lying, regenerate the T1 specs for three objects on cells B, C and D, and record the 12-12 cell checks, placement rules, speed choice and retaken empty start photo. |
| `de6743c` | `e36794e` | Retake the empty pad photo after the chair behind the pad was moved, and log warm-up t02 with the stale-photo verification miss it exposed. |
| `be25171` | `e30b30a` | Photograph the placement pad from the park pose so the arm no longer detours to the start pose after each place, check the medbox there with project 2's pad finder against the scene library photo (rtlookpad), and fix the review's findings on the agent-A pad view pose, the registration prompt and the tests. |
| `4fbf11d` | `37ce57b` | Log the warm-up t02 rerun, the first real run with the pad photographed from park, and its grasp records. |
| `478007c` | `c260191` | Note that the unexplained 03:43 file revert on 12-12 was the user's Claude Code rewind. |
| `2e3217b` | `cc7f337` | Log warm-up t01, a strict success with the D3 put-back found and re-placed in the final sweep, and its grasp records. |
| `a64002e` | `ba6f615` | Log warm-up t03, where the cup at cell D was missed twice and later placed upside down but passed by the verifier, and the evidence that upright objects fail at cell D. |
| `e78f67e` | `71a927f` | Note in the warm-up t03 log that the user confirmed touching the cup, so its inversion was partly human-caused. |
| `da2c6c5` | `8c56e19` | Allow copying files from the vendor package now that the user reports the vendor permits use and secondary development, with source headers, inventory entries and the firmware Wi-Fi credentials stripped. |
| `cff5b38` | `73bd5a1` | Record that the arm stays in the UK while the user decides whether to take the desktop. |
| `2fb750c` | `db11179` | Add experimental landing correction for upright cups and toner bottles with offline tests. |
| `7ba1632` | `10b8edf` | Preserve the December 12 research log, private handoff and external review. |
| `617fc4b` | `b0c14b9` | Restore demo and trial recording, reject unsupported slot teaching and skip incompatible pad views. |
| `92fbc43` | `d58b992` | Mark the signal forwarding test child ready only after entering its interrupt handler scope. |
| `3c56efb` | `b3f1241` | Apply the same readiness ordering to the SIGINT and parent exit tests. |
| `ac9464c` | `2bed4bd` | Record seven D-cell compensation acceptance runs and control evidence |
| `e11ccc3` | `a07a5c8` | Verify single-item placements by default and require upright cups on the pad |
| `1d1e6b0` | `131724a` | Freeze T1 three-object ten-card protocol and pin calibration and runtime inputs |
| `599e212` | `bf9e36e` | Record immutable T1 freeze commit before the first physical trial |
| `d1274fa` | `74c19a9` | Archive first T1 ten-card run, scoring caveats and USB incident evidence index |
| `2221bbb` | `097ec72` | Document t01 physical placement success and separate protocol adjudication |
| `c386887` | `e53c192` | Replay T1 toner evidence offline and prepare RT-New pilot and remote checks |
| `423eee0` | `f1f6b81` | Archive P0 gripper endpoint evidence and RT-New pilot status |
| `a14152a` | `5c462c8` | Reject demonstration traces that end on the selected closed interval |
| `d1d4aec` | `f45bce8` | Archive isolated N02 travel review and paired N01 visual controls |
| `79d5bf8` | `524e537` | Record N02 unloaded control and isolate contact simulation from motion |
| `54932ba` | `1d2c67d` | Compare paired N02 gripper traces offline without a prescribed object width |
| `314ea0b` | `0c08822` | Check N02 gripper reference errors against twelve historical replays and record firmware probe limits |
| `75c3470` | `882f1f6` | Rehearse an isolated empty gripper cycle and test N02 travel fault handling offline |
| `8fc077d` | `9858b68` | Guard one supervised N02 empty gripper calibration and test the serial packet path |
| `1b2eee2` | `8a44816` | Record the N02 first-step abort and allow one bounded observation window at startup |
| `a983971` | `ceed866` | Record the second N02 startup abort and cumulative shoulder and elbow drift |
| `5aa556f` | `23a55f3` | Stage the empty N02 cycle at the original gripper cap and retain the previous arm targets |
| `b65a485` | `6ce8ba1` | Record the successful 2200 empty gripper cycle with directional feedback |
| `834aeb9` | `acab8d5` | Record N02 wood trial without bilateral contact and compare unloaded readings |
| `4ea1380` | `06fc08c` | Record N02 wood trial at 2573 with object displacement and unverified hold |
| `00df190` | `3056bf8` | Estimate lateral chopstick offset in open wrist hover frames |
| `2cd2156` | `46bdb45` | Record improved N02 wrist alignment and isolate the early stop at 2290 |
| `8bc5244` | `b1db220` | Recheck transient N02 gripper lag at a fixed target before advancing |
| `20b2cf1` | `6383386` | Record two fixed-target rechecks and the N02 wood trial reaching 2573 |
| `77e5745` | `65ea176` | Gate the supervised N02 extension on fresh progress at 2573 |
| `e77d39b` | `b88a841` | Record N02 trial at 2600 and reproduce grip release during simulated lift |
| `babc1d1` | `137816f` | Widen the gripper limit per object up to a user-set ceiling, add an in-place gripper open, and record the first eye-drop bottle grasp |
| `298106a` | `9ca031d` | Record the eye-drop bottle runs at cell D, the shoulder fault and recovery, and the landing correction added for it |
| `e33c80b` | `b144148` | Record the corrected eye-drop bottle grasp at cell D and close the N01 supplement |
| `0dc3c32` | `25c6747` | Find thin objects split into fragments or reduced to hairlines, restrict locate to the region bounds, and record the first chopstick grasp |
