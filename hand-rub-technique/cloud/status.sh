#!/bin/bash
# Is the training instance still running, and what is it doing?
cd "$(dirname "$0")/.."; B=$(cat cloud/.state/bucket); ID=$(cat cloud/.state/instance)
aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].[InstanceType,State.Name,LaunchTime]' --output text
aws s3 cp "s3://$B/log.txt" - 2>/dev/null | grep -E "^[0-9]{2}:[0-9]{2}:[0-9]{2} |RESULT|chosen|Macro|in use|NOT put|Error|Traceback" | tail -25
