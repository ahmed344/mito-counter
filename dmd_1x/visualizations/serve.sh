#!/usr/bin/env bash
# Serve one DMD report at a time, with only its public assets mounted read-only.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
case "${1:-}" in
    -h|--help)
        echo "Usage: $0 [--components | --filtered | --pilot | --triage | --split | --cohort CONFIG] [PORT]"
        echo "The default is the main DMD cohort at http://127.0.0.1:8772/"
        exit 0 ;;
    --components|--regular-review) site=components; port=8771; shift ;;
    --split) site=comparisons/split/4-2; port=8770; shift ;;
    --triage) site=comparisons/triage/4-2; port=8768; shift ;;
    --pilot) site=pilot; port=8766; shift ;;
    --filtered) site=comparisons/cohort/4-2-filtered; tables=intermediate/filtered; port=8769; shift ;;
    --cohort)
        choice=${2:?Missing configuration}
        case "$choice" in 4|4-1|4-2|4-8|4-1-2-8) ;; *) exit 2 ;; esac
        site="comparisons/cohort/$choice"
        tables="tests/measurements/$choice"
        port=8767
        shift 2 ;;
    *)
        site=cohort
        tables=measurements
        port=8772
        if [[ ${1:-} == --regular ]]; then shift; fi ;;
esac
port=${1:-$port}
[[ $# -le 1 && $port =~ ^[1-9][0-9]{3,4}$ && $port -le 65535 ]] || exit 2
mapfile -t matches < <(docker ps -a --filter "label=devcontainer.local_folder=$repo" --format '{{.Names}}')
if [[ ${#matches[@]} -ne 1 ]]; then
    echo "Expected one Dev Container for $repo." >&2
    exit 1
fi
container=${matches[0]}
source_dir=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/workspaces/mito-counter"}}{{.Source}}{{end}}{{end}}' "$container")
data=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/workspaces/mito-counter/data"}}{{.Source}}{{end}}{{end}}' "$container")
[[ $repo == "$source_dir" && -n $data ]]
results="$data/DMD_1X/results"
review="$results/visualizations/$site"
image=$(docker inspect --format '{{.Image}}' "$container")
mounts=()
mount_asset() {
    [[ -e "$1" && ! -L "$1" ]]
    mounts+=(--mount "type=bind,src=$1,dst=/review/$2,readonly")
}
if [[ "$site" == components || "$site" == comparisons/split/* ]]; then
    for asset in index.html data.js images components.csv; do
        mount_asset "$review/$asset" "$asset"
    done
elif [[ "$site" == comparisons/triage/* ]]; then
    for asset in index.html data.js images methods.md scores.csv feature_summary.csv ablation.csv proposed_exclusions.csv preview_counts.csv expanded_counts.csv preview expanded; do
        mount_asset "$review/$asset" "$asset"
    done
elif [[ "$site" != pilot ]]; then
    for asset in index.html fields qc; do
        mount_asset "$review/$asset" "$asset"
    done
    # From the server root, the report's relative download URLs resolve to /<tables>/<asset>.
    for asset in measurements.csv measurements_cleaned.csv fields.csv animals.csv paired.csv contrasts.csv spatial.csv diagnostics.json tissue_qc.csv disconnected_qc.csv; do
        mount_asset "$results/$tables/$asset" "$tables/$asset"
    done
else
    for asset in index.html data.js images masks; do
        mount_asset "$review/$asset" "$asset"
    done
fi
exec docker run --detach --rm --init --pull=never --read-only --name "mito-repeat-review-$port" \
    --cap-drop=ALL --security-opt=no-new-privileges --user vscode \
    --publish "127.0.0.1:$port:$port" "${mounts[@]}" --workdir /review \
    "$image" python -B -m http.server "$port" --bind 0.0.0.0
