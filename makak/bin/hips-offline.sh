#!/bin/bash
# hips-offline.sh <command...>: run a Hipsgen job with the index.html template
# served locally (hips-template-proxy.py) instead of from CDS, which has been
# offline since Nov 2026. Works with any command that ends up running java
# (passed through JAVA_TOOL_OPTIONS), e.g. asarina-skymap ... hips.
D=$(dirname "$(readlink -f "$0")")
TEMPLATE=${HIPS_TEMPLATE:-/storage2/reprocess/hips-landing-page-template.html}
coproc PROXY { exec python3 -I "$D/hips-template-proxy.py" "$TEMPLATE"; }
trap 'kill $PROXY_PID 2>/dev/null' EXIT
read -r -t 10 PORT <&"${PROXY[0]}" || { echo "hips-offline: proxy did not start" >&2; exit 1; }
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:+$JAVA_TOOL_OPTIONS }-Dhttp.proxyHost=127.0.0.1 -Dhttp.proxyPort=$PORT"
"$@"
