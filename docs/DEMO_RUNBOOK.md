# Live Demo Runbook: Early-Stage DR Detection

Use this on the day of the review. It has three parts: show the cloud (3 minutes), run the live test and read the accuracy (7 minutes), and a backup plan if the internet fails. Everything is run from the project folder on your laptop:

```bash
cd ~/Desktop/major_project
```

> The GPU machine bills per second while it is running. Always finish with:  bash scripts/demo_cloud.sh stop


## 1. The night before (15 minutes)

1. **Check your AWS login:**  aws sts get-caller-identity   (the Arn must end in user/early-dr-arpit). If it fails, run  aws configure --profile early-dr  and enter your access key.
2. **Check the SSH key exists:**  ls -l ~/.ssh/early-dr-key.pem   (if the permissions are wrong:  chmod 400 ~/.ssh/early-dr-key.pem).
3. **Do a full dry run:**  bash scripts/demo_cloud.sh start,  then  quick,  then  stop.  It costs a few rupees and proves everything works from your current network. (Done once already: start took 153 s, quick took 3.5 min, and the numbers matched exactly.)
4. **Check the backup plan:**  bash scripts/demo_local.sh   (about 2 minutes, no internet needed).
5. **Open the slides** and save a PDF copy of them. Charge the laptop. Carry a phone hotspot in case the room Wi-Fi blocks SSH.


## 2. Show the cloud (3 minutes)

Say: "Everything ran on AWS in Mumbai. This is what we built." Run these read-only commands and point at the output:

| What to show | Command | What the guide sees |
|---|---|---|
| Private storage | aws s3 ls s3://early-dr-arpit-data/ | Folders: data, cache, runs, logs, splits |
| Size of the results | aws s3 ls s3://early-dr-arpit-data/runs/ --recursive --human-readable --summarize / tail -2 | Trained models and metrics stored in S3 |
| Our two machines | aws ec2 describe-instances --filters Name=tag:project,Values=early-dr --query "Reservations[].Instances[].[Tags[?Key=='Name']/[0].Value,InstanceType,State.Name]" --output table | early-dr-dataprep (c7i.2xlarge) and early-dr-gpu (g6e.xlarge), both stopped |
| GPU machine status | bash scripts/demo_cloud.sh status | stopped (so no cost right now) |

If you also want to show the AWS web console: sign in to https://899628690655.signin.aws.amazon.com/console, choose the region Asia Pacific (Mumbai), open S3 > early-dr-arpit-data and EC2 > Instances. (The console password for the limited user must be set once by the account owner under IAM > Users > early-dr-arpit > Security credentials.)

> Security points to mention: no root account used, a limited IAM user, a private encrypted S3 bucket, no access keys stored on the machines, firewall open only to the presenter's laptop, and automatic shutdown after 3 hours.


## 3. The live test (7 minutes)

| # | Run this | Say this | You will see |
|---|---|---|---|
| 1 | bash scripts/demo_cloud.sh start | Booting a cloud GPU and opening the firewall for this laptop only. | 2 to 5 minutes. Ends with READY and a public address. START THIS 10 MINUTES BEFORE THE GUIDE ARRIVES. |
| 2 | bash scripts/demo_cloud.sh gpu | This is the cloud GPU. | NVIDIA L40S (46 GB) or A10G (23 GB), depending on which one AWS gives us |
| 3 | bash scripts/demo_cloud.sh data | 11,118 photos, frozen split, two trained models. | 11,118 photos stored in S3; split sizes 7,742 / 1,082 / 2,225; two trained models (about 108 MB each). A fresh machine loads only the 2,225 test photos. |
| 4 | bash scripts/demo_cloud.sh quick | Now we test both models on 400 random photos they have never seen. The true grade is known for every photo. | Progress lines, then the result block for each model (numbers below). About 3.5 minutes in the dry run (the tiled model alone took 48 s on the A10G). |
| 5 | (opens automatically) | These heatmaps show where the model looked. | heatmaps_mil.png opens on your laptop |
| 6 | bash scripts/demo_cloud.sh full  (optional) | Now all 2,225 test photos: this reproduces the numbers in our report. | Tiled MIL 83.0% accuracy, baseline 72.1%. A few minutes (time it in the dry run). |
| 7 | bash scripts/demo_cloud.sh stop | Machine stopped: billing for the GPU ends. | GPU machine is now: stopped |


## What the quick test will print

The 400 photos are a fixed random sample of the test set (the same photos every time), so the numbers are repeatable. They were computed from the saved predictions of the real run, so the live output should match (a difference of 0.1 to 0.3 points is possible from GPU rounding).

| 400 random test photos | Tiled MIL (ours) | ConvNeXt-Tiny baseline |
|---|---|---|
| Accuracy | 82.0% | 74.2% |
| Macro-F1 | 0.735 | 0.668 |
| Agreement with graders (QWK) | 0.905 | 0.871 |
| Grade 1 (mild) found | 71.1% | 75.6% |
| Recall: grade 0 / 1 / 2 | 93% / 71% / 45% | 84% / 76% / 34% |
| Healthy photos (246) wrongly called mild | 18 | 38 |

In the "Stages 0 / 1 / 2 in detail" lines you should see, for the tiled model: true grade 0 (246 photos): called 0 -> 228, called 1 -> 18; true grade 1 (45 photos): called 0 -> 3, called 1 -> 32, called 2 -> 9; true grade 2 (64 photos): called 1 -> 28, called 2 -> 29.


## What to say about the numbers

- **Our tiled model is more accurate** (82% vs 74% here) and agrees better with human graders.
- **Both find most mild cases**, far better than the earlier models (about half). The baseline finds a few more mild cases, but only because it also calls 38 healthy eyes mild (ours: 18).
- **Stage 2 (moderate) is the hardest**: many are called mild, one step away. Neighbouring stages are also where human graders disagree most.
- **Be honest about size:** with only 45 mild photos in the sample, one or two photos move the mild-recall number by several points. The full 2,225-photo test gives the stable figures (tiled model: 83.0% accuracy, 70.7% of mild found).


## 4. If something goes wrong

| Problem | Fix |
|---|---|
| start says "AWS has no spare capacity to restart the saved machine" | Normal: this happened in the dry run. The script automatically launches a temporary GPU machine in another zone (it prints which) and loads the data from S3. Just wait for READY. stop deletes it. |
| start says no GPU capacity in any zone | Rare. Wait 10 minutes and run start again, or go to Plan B (laptop). |
| Cannot connect (timeout) after start | Your network changed. Run start again: it re-opens the firewall for your current address. School networks sometimes block port 22: use your phone hotspot. |
| aws: Unable to locate credentials / token expired | aws configure --profile early-dr  and enter your key. Check:  echo $AWS_PROFILE  (should be early-dr). |
| Permission denied (publickey) | chmod 400 ~/.ssh/early-dr-key.pem  and make sure the key file is the one created for early-dr-key. |
| quick fails with a Python error | Run  bash scripts/demo_cloud.sh start  again (it copies the latest code), then quick. If still failing, use Plan B. |
| Wi-Fi is down | Plan B below. Say: "The same test runs on this laptop, with 100 photos." |


## 5. Plan B: run it on the laptop (no internet, about 2 minutes)

```bash
cd ~/Desktop/major_project
bash scripts/demo_local.sh
```

This tests both models on a balanced pack of 100 unseen test photos (20 per grade) using the laptop's GPU. Because the pack has equal numbers of every grade (much harder than the real mix, where most photos are healthy), accuracy is lower: about 76% for the tiled model and 67% for the baseline. Explain that this is expected for a balanced pack and point to the 2,225-photo result in the slides for the real figure.


## 6. Questions the guide may ask

| Question | Short answer |
|---|---|
| Why is accuracy only 83% and not 95%? | Grades are ordered and neighbouring grades look alike; even human graders disagree there. 95% would be suspicious. Our QWK of 0.906 shows errors are mostly one grade off. |
| Is the test set really unseen? | Yes: MMRDR's own test split, plus we removed 69 training photos that were copies of test photos (checked by image fingerprint and by eye). |
| Why tiles? | Mild DR is defined by microaneurysms, a few pixels wide. Shrinking to 224 px erases them; tiles keep full detail. |
| What is QWK? | A score of agreement with human graders that counts distant mistakes more than near ones. 1.0 is perfect. |
| Why not just report Grade 1 recall? | Because a model can score high by calling everything mild. We report precision and false alarms too. |
| How does it work on other hospitals? | Worse: baseline drops to 62% on DDR, mostly Grade 2 called Grade 1 because graders there draw the line differently. Tiled model on DDR is still to be run. |
| Is the heatmap proof the model is right? | Not yet. It is a visual aid; we will score it against doctor-drawn lesion outlines in the next phase. |
| What is left to do? | Fix the epoch-selection rule, test on more datasets, score heatmaps, build the web app. |
| How much did the cloud cost? | A few hours of GPU time in total; machines are stopped when idle. Check the AWS bill for exact figures. |
