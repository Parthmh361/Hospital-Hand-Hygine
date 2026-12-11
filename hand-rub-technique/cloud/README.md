# Training on AWS EC2

One GPU instance downloads the public datasets itself, computes features with two image models
(DINOv2 small and base), compares settings on validation data, trains the final model with the best one,
calibrates it, uploads everything to a private S3 bucket, and terminates itself (at the latest after 6 hours).
Only the code goes up: no videos, teaching recordings or results leave the Mac.

## Before the first run (once)
1. The AWS account must be fully activated (EC2 and S3 work in the console).
2. Use an IAM user or role for the CLI, not the root user's access keys.
3. GPU quota: `aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-DB2E81BA --desired-value 16 --region us-east-1`
   (16 vCPUs for a g6.4xlarge). Approval can take hours to days for a new account.

## Run
```
bash cloud/launch.sh              # g6.4xlarge: 1x NVIDIA L4, 16 vCPU, 64 GB; about $1.32/hour, about 4 hours
bash cloud/status.sh              # state and progress
bash cloud/fetch.sh               # models to runs/, reports to reports/cloud; nothing local is replaced
python -m tools.models use <name> # put a cloud model in use if it scored better
bash cloud/stop.sh                # terminate early
```
The app picks the image model a trained model was built on automatically (`backbone` in model.pt).
Leftovers that cost little but are not deleted automatically: the S3 bucket (cloud/.state/bucket), the IAM role
`handwash-train` and the security group `handwash-train`.
