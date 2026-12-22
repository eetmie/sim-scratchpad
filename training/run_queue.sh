#!/bin/bash
# Run the commands in a file one after another; lines may be appended while it runs. "END" stops it.
#     run_queue.sh ../logs/act/queue.txt
# Each line is "name<TAB>command"; its output goes to name.log beside the file, the results to queue.log.
# QUEUE.done remembers how many lines were started, so starting it again goes on after them; a job that was cut off is
# not run again. Delete QUEUE.done to start from the top.
queue=$(realpath "$1"); folder=$(dirname "$queue"); cd "$(dirname "$(realpath "$0")")" || exit 1
log() { echo "$(date '+%F %H:%M') $*" >> "$folder/queue.log"; }
exec 9> "$queue.lock"
flock -n 9 || { echo "$queue is already being worked through" >&2; exit 1; }
first() { printf '%s' "$(sed -n "1,$1p" "$queue")" | sha1sum | cut -d' ' -f1; }
line=0
if [ -s "$queue.done" ]; then
    read -r line sum < "$queue.done"
    if [ "$sum" != "$(first "$line")" ]; then
        echo "The first $line lines of $queue were already started and have changed since; delete $queue.done to start from the top" >&2
        exit 1
    fi
    case "$(tail -n 1 "$folder/queue.log" 2> /dev/null)" in *" started") log "the last job was cut off and is not run again";; esac
fi
while true; do
    entry=$(sed -n "$((line + 1))p" "$queue")
    if [ -z "$entry" ]; then sleep 10; continue; fi
    line=$((line + 1))
    echo "$line $(first "$line")" > "$queue.done"
    [ "$entry" = END ] && break
    name=${entry%%$'\t'*}; command=${entry#*$'\t'}
    log "$name started"
    bash -c "$command" > "$folder/$name.log" 2>&1 9>&-
    code=$?
    log "$name ended with code $code"
done
log "queue finished"
