#!/bin/bash
D=$(cat /harness/deadline); N=$(date +%s); R=$((D-N))
if [ $R -le 0 ]; then echo "expired"; else printf "%d:%02d remaining (h:mm)\n" $((R/3600)) $(((R%3600)/60)); fi
