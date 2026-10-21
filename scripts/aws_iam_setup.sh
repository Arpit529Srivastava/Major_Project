#!/usr/bin/env bash
# One-time IAM setup for the Early DR project. Run it yourself while logged in as root:
#   bash scripts/aws_iam_setup.sh
# Creates (all free):
#   - policy  EarlyDRProjectAccess : S3 on early-dr-* buckets, pass the early-dr-ec2 role
#   - group   early-dr-team        : EC2, Service Quotas, change own password + the policy above
#   - user    early-dr-arpit       : member of early-dr-team (no password or keys; set those in the console)
#   - role    early-dr-ec2         : for the GPU instance; S3 early-dr-* + SSM, with an instance profile
# Safe to re-run: anything that already exists is skipped.
set -uo pipefail

USER_NAME="${1:-early-dr-arpit}"
ACCT=$(aws sts get-caller-identity --query Account --output text) || exit 1
TMP=$(mktemp -d)

cat > "$TMP/project-policy.json" <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "ListBuckets", "Effect": "Allow", "Action": ["s3:ListAllMyBuckets", "s3:GetBucketLocation"], "Resource": "*"},
    {"Sid": "ProjectBuckets", "Effect": "Allow", "Action": "s3:*",
     "Resource": ["arn:aws:s3:::early-dr-*", "arn:aws:s3:::early-dr-*/*"]},
    {"Sid": "PassProjectRole", "Effect": "Allow", "Action": ["iam:PassRole", "iam:GetRole"],
     "Resource": "arn:aws:iam::${ACCT}:role/early-dr-ec2"},
    {"Sid": "LaunchWizardReads", "Effect": "Allow",
     "Action": ["iam:ListInstanceProfiles", "iam:ListRoles", "ssm:GetParameter", "ssm:GetParameters"], "Resource": "*"}
  ]
}
EOF
cat > "$TMP/ec2-trust.json" <<'EOF'
{"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
EOF
cat > "$TMP/ec2-s3.json" <<'EOF'
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"], "Resource": "arn:aws:s3:::early-dr-*"},
  {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"], "Resource": "arn:aws:s3:::early-dr-*/*"}]}
EOF

run() { "$@" >/dev/null 2>"$TMP/err" && echo "  ok      $*" | cut -c1-110 \
        || { grep -q -E "EntityAlreadyExists|already" "$TMP/err" && echo "  exists  $*" | cut -c1-110 \
             || { echo "  FAILED  $*"; cat "$TMP/err"; }; }; }

POLICY_ARN="arn:aws:iam::${ACCT}:policy/EarlyDRProjectAccess"
echo "Creating IAM resources in account ending ${ACCT: -4}"
run aws iam create-policy --policy-name EarlyDRProjectAccess --policy-document "file://$TMP/project-policy.json"
run aws iam create-group --group-name early-dr-team
for arn in arn:aws:iam::aws:policy/AmazonEC2FullAccess arn:aws:iam::aws:policy/ServiceQuotasFullAccess \
           arn:aws:iam::aws:policy/IAMUserChangePassword "$POLICY_ARN"; do
  run aws iam attach-group-policy --group-name early-dr-team --policy-arn "$arn"
done
run aws iam create-user --user-name "$USER_NAME" --tags Key=project,Value=early-dr
run aws iam add-user-to-group --user-name "$USER_NAME" --group-name early-dr-team
run aws iam create-role --role-name early-dr-ec2 --assume-role-policy-document "file://$TMP/ec2-trust.json" \
    --tags Key=project,Value=early-dr
run aws iam put-role-policy --role-name early-dr-ec2 --policy-name early-dr-s3 --policy-document "file://$TMP/ec2-s3.json"
run aws iam attach-role-policy --role-name early-dr-ec2 --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
run aws iam create-instance-profile --instance-profile-name early-dr-ec2
run aws iam add-role-to-instance-profile --instance-profile-name early-dr-ec2 --role-name early-dr-ec2
rm -rf "$TMP"

cat <<MSG

Done. Next, in the AWS console (as root, once):
  IAM > Users > $USER_NAME > Security credentials > Enable console access > set your own password.
  Sign-in URL for this user: https://${ACCT}.signin.aws.amazon.com/console
Then log the CLI in as this user instead of root:
  aws login        (sign in as $USER_NAME in the browser)
MSG
