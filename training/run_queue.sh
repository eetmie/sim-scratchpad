#!/bin/bash
# Run the commands in a file one after another; lines may be appended while it runs. "END" stops it.
#     run_queue.sh ../logs/act/queue.txt
# Each line is "name<TAB>command"; its output goes to name.log beside the file, the results to queue.log.
queue=$(realpath "$1"); folder=$(dirname "$queue"); cd "$(dirname "$(realpath "$0")")" || exit 1
line=0
while true; do
    entry=$(sed -n "$((line + 1))p" "$queue")
    if [ -z "$entry" ]; then sleep 10; continue; fi
    line=$((line + 1))
    [ "$entry" = END ] && break
    name=${entry%%$'\t'*}; command=${entry#*$'\t'}
    echo "$(date '+%F %H:%M') $name started" >> "$folder/queue.log"
    bash -c "$command" > "$folder/$name.log" 2>&1
    code=$?
    echo "$(date '+%F %H:%M') $name ended with code $code" >> "$folder/queue.log"
done
echo "$(date '+%F %H:%M') queue finished" >> "$folder/queue.log"
