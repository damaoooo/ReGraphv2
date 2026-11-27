"""Lossless schema adapter for author s2v's dormant opcode input.

The numerical annotations and sparse-encoded opcode features use different
upstream field names. No graph, opcode count, ordering or value is changed.
"""
import argparse
import json
from pathlib import Path


def pad_opcode_capacity(data, observed, capacity=200):
    """Append only zero columns to unchanged upstream count matrices.

    Counter.most_common(200) returns at most200 entries. No vocabulary tokens
    are invented: sparse coordinates/values remain byte-for-byte unchanged.
    """
    if not 0 < observed <= capacity:
        raise ValueError('Invalid observed vocabulary size')
    for functions in data.values():
        for features in functions.values():
            prefix, separator, columns = features['opc'].rpartition('::')
            if not separator or int(columns) != observed:
                raise ValueError('Upstream opcode matrix width does not match vocabulary')
            features['opc'] = prefix + separator + str(capacity)
    return data


def gmn_to_s2v(data):
    result = {}
    for idb, funcs in data.items():
        result[idb] = {}
        for address, features in funcs.items():
            if set(features) != {'graph', 'opc'}:
                raise ValueError('Unexpected GMN feature keys at %s:%s' % (idb,address))
            # Paper model input capacity stays200, including unused zero columns.
            if int(features['opc'].split('::')[-1]) != 200:
                raise ValueError('Expected 200 opcode columns at %s:%s' % (idb,address))
            result[idb][address] = {'adj_mat': features['graph'],
                                   'features_mat':features['opc']}
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    converted=gmn_to_s2v(json.loads(args.input.read_text()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pending=args.output.with_suffix(args.output.suffix+'.partial')
    pending.write_text(json.dumps(converted))
    pending.replace(args.output)
