#!/usr/bin/env bash
# Run on the Euler login node: list GPU types per node and partition limits.
# Only queries Slurm; runs nothing on the login node.
set -euo pipefail
echo "== GPU nodes (node, partition, gres)"
sinfo -N -h -o "%N %P %G" | grep -i "gpu:" | sort -u
echo
echo "== partition time limits"
sinfo -h -o "%P %l" | sort -u
echo
echo "== my associations (accounts/partitions I can use)"
sacctmgr -n show assoc user="$USER" format=account,partition,qos 2>/dev/null || echo "sacctmgr not available"
