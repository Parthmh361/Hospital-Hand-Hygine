#!/bin/bash
# Start one GPU instance that trains and then terminates itself.   bash cloud/launch.sh [instance-type]
# Needs: an activated AWS account and a GPU quota ("Running On-Demand G and VT instances", or the Spot one) of at
# least the instance's vCPUs. Sets up the bucket, role and security group first, so a re-run after the quota is
# approved only starts the instance. Prefer CLI credentials of an IAM user or role over the root user's.
set -euo pipefail
cd "$(dirname "$0")/.."
TYPE="${1:-g6.4xlarge}"          # 1x NVIDIA L4 24 GB, 16 vCPU, 64 GB, 600 GB local NVMe; about $1.32/hour on demand
MAX_HOURS=6                      # hard stop, whatever happens
REGION="$(aws configure get region || echo us-east-1)"
STATE=cloud/.state; mkdir -p "$STATE"

aws ec2 describe-vpcs --region "$REGION" >/dev/null || { echo "EC2 is not active on this account yet."; exit 1; }
# private bucket for code in and results out (random name: bucket names are public)
B=$(cat "$STATE/bucket" 2>/dev/null || echo "handwash-train-$(openssl rand -hex 4)")
if ! aws s3api head-bucket --bucket "$B" 2>/dev/null; then
  if [ "$REGION" = us-east-1 ]; then aws s3api create-bucket --bucket "$B" --region "$REGION" >/dev/null
  else aws s3api create-bucket --bucket "$B" --region "$REGION" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null; fi
  aws s3api put-public-access-block --bucket "$B" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi
echo "$B" > "$STATE/bucket"

# code only: no videos, no teaching recordings, no results leave this Mac
git archive --format=tar HEAD > "$STATE/code.tar"
tar rf "$STATE/code.tar" data/raw/pskus/statistics-with-locations.csv models/hand_landmarker.task
gzip -f "$STATE/code.tar"
aws s3 cp "$STATE/code.tar.gz" "s3://$B/code.tgz" --only-show-errors
aws s3 cp cloud/job.sh "s3://$B/job.sh" --only-show-errors

# role: this bucket only, plus Session Manager for optional shell access (no SSH port is opened)
ROLE=handwash-train
if ! aws iam get-role --role-name $ROLE >/dev/null 2>&1; then
  aws iam create-role --role-name $ROLE --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name $ROLE --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam create-instance-profile --instance-profile-name $ROLE >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name $ROLE --role-name $ROLE
  sleep 10
fi
aws iam put-role-policy --role-name $ROLE --policy-name bucket --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
  {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\"],\"Resource\":\"arn:aws:s3:::$B/*\"},
  {\"Effect\":\"Allow\",\"Action\":\"s3:ListBucket\",\"Resource\":\"arn:aws:s3:::$B\"}]}"

# security group with no inbound rules
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --region "$REGION" --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=handwash-train Name=vpc-id,Values="$VPC" --region "$REGION" --query 'SecurityGroups[0].GroupId' --output text)
[ "$SG" = None ] && SG=$(aws ec2 create-security-group --group-name handwash-train --description "training, no inbound" --vpc-id "$VPC" --region "$REGION" --query GroupId --output text)

# newest AWS Deep Learning AMI with PyTorch on Ubuntu 24.04
AMI_PARAM=$(aws ssm get-parameters-by-path --path /aws/service/deeplearning/ami/x86_64 --recursive --region "$REGION" \
  --query "Parameters[?contains(Name,'gpu-pytorch') && contains(Name,'ubuntu-24.04') && contains(Name,'latest/ami-id')].Name" \
  --output text | tr '\t' '\n' | sort -V | tail -1)       # Ubuntu 24.04: its Python has wheels for every package used
[ -n "$AMI_PARAM" ] || { echo "No Deep Learning PyTorch AMI found in $REGION"; exit 1; }
AMI=$(aws ssm get-parameter --name "$AMI_PARAM" --region "$REGION" --query Parameter.Value --output text)

USERDATA=$(cat <<UD
#!/bin/bash
shutdown -h +$((MAX_HOURS * 60))
[ -d /opt/dlami/nvme ] && chown ubuntu:ubuntu /opt/dlami/nvme
aws s3 cp s3://$B/job.sh /var/tmp/job.sh
sudo -u ubuntu -i bash /var/tmp/job.sh $B
UD
)
# GPU quota, checked last so everything above is ready the moment it is approved
NEED=$(aws ec2 describe-instance-types --instance-types "$TYPE" --region "$REGION" --query 'InstanceTypes[0].VCpuInfo.DefaultVCpus' --output text)
HAVE=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --region "$REGION" --query 'Quota.Value' --output text)
SPOTQ=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-3819A6DF --region "$REGION" --query 'Quota.Value' --output text)
MARKET=()
if [ "${HAVE%.*}" -lt "$NEED" ]; then
  if [ "${SPOTQ%.*}" -ge "$NEED" ]; then
    MARKET=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
    echo "Using a Spot instance (cheaper; AWS may stop it early, then run this again)."
  else
    echo "Setup done (bucket $B, role $ROLE, security group $SG). Not started: GPU quota is $HAVE vCPUs on demand"
    echo "and $SPOTQ Spot; $TYPE needs $NEED. Run this script again once AWS approves the pending request."
    exit 2
  fi
fi

ID=$(aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type "$TYPE" \
  --iam-instance-profile Name=$ROLE --security-group-ids "$SG" \
  --instance-initiated-shutdown-behavior terminate \
  --metadata-options HttpTokens=required,HttpEndpoint=enabled \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=handwash-train}]' \
  ${MARKET[@]+"${MARKET[@]}"} --user-data "$USERDATA" --query 'Instances[0].InstanceId' --output text)
echo "$ID" > "$STATE/instance"
echo "Started $ID ($TYPE, $AMI_PARAM). It stops by itself when done, at the latest in $MAX_HOURS hours."
echo "Watch:  bash cloud/status.sh      Results: bash cloud/fetch.sh      Stop now: bash cloud/stop.sh"
