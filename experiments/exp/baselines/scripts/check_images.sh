#!/usr/bin/env bash
# Compare the content (RootFS layer diff IDs + Config) of the baseline images locally vs pve1/pve2.
# Image IDs differ between the local containerd image store and pve's overlay2 store, so IDs are not comparable.
for img in rell-gmn:cpu rell-s2v:cpu rell-asm2vec:cpu; do
  l=$(docker image inspect -f '{{json .RootFS.Layers}}{{json .Config.Cmd}}{{json .Config.Env}}{{json .Config.WorkingDir}}' "$img" | sha256sum | cut -c1-16)
  for h in pve1 pve2; do
    r=$(ssh -o BatchMode=yes "$h" "docker image inspect -f '{{json .RootFS.Layers}}{{json .Config.Cmd}}{{json .Config.Env}}{{json .Config.WorkingDir}}' $img" | sha256sum | cut -c1-16)
    [ "$l" = "$r" ] && echo "$h $img content-identical $l" || echo "$h $img DIFFERENT local=$l remote=$r"
  done
done
