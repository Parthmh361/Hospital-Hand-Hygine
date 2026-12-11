#!/bin/bash
# Terminate the training instance now (results already uploaded to S3 are kept).
cd "$(dirname "$0")/.."; aws ec2 terminate-instances --instance-ids "$(cat cloud/.state/instance)" --query 'TerminatingInstances[0].CurrentState.Name' --output text
