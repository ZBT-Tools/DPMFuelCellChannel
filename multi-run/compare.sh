#!/usr/bin/env bash
for i in {0..24}; do
	./CompareJson.py "python/python-dpm-start-$i-L337.json" "matlab/matlab-dpm-start-$i-L369.json" | grep -e ERROR
done



