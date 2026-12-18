# Sourced by the football jobs: run python_envs/terl-football from node-local disk.
#
# On 2026-12-18 (job 6896775, n185) the node kept evicting the env's mapped
# libraries from memory and re-reading them from Lustre: about 5 TB read per
# worker, and no trial finished for two hours.  A local copy avoids Lustre.
# Needs $BASE.  The copy is deleted when the job's script exits.
LOCAL_ENV=/tmp/${USER}_terl-football_${SLURM_JOB_ID:?run inside a Slurm job}
trap 'rm -rf "$LOCAL_ENV"' EXIT
mkdir -p "$LOCAL_ENV" || exit 1
t0=$SECONDS
# The env is 88,000 small files: copying them one by one from Lustre took about
# 17 minutes, so unpack a single archive when there is one.  Delete the archive
# after changing the env; jobs then fall back to copying the directory.
ARCHIVE=$BASE/python_envs/terl-football.tar
if [ -f "$ARCHIVE" ]; then
    tar -C "$LOCAL_ENV" -xf "$ARCHIVE" \
        || { echo "unpacking $ARCHIVE to $LOCAL_ENV failed"; exit 1; }
else
    ( set -o pipefail
      tar -C "$BASE/python_envs/terl-football" -cf - . | tar -C "$LOCAL_ENV" -xf - ) \
        || { echo "copying the env to $LOCAL_ENV failed"; exit 1; }
fi
source "$BASE/miniforge-aarch64/etc/profile.d/conda.sh"
conda activate "$LOCAL_ENV" || exit 1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
[ "$(command -v python)" = "$LOCAL_ENV/bin/python" ] \
    || { echo "python is $(command -v python), not the local copy"; exit 1; }
echo "env copied to $LOCAL_ENV in $((SECONDS - t0)) s on $(hostname)"
