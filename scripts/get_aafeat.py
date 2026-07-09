# python
#import dependencies
import peptides
import pandas as pd
import argparse

# This script is used for feature extraction from an amino acid descriptor

def compute_features(df, seqcol, ycol, feature):
    # Available features: available: blosum_indices fasgai_vectors ms_whim_scores protfp_descriptors st_scales t_scales vhse_scale z_scales
    # and many more (refer to peptides package in github: https://github.com/althonos/peptides.py)

    # Get features from a descriptor
    data1=[[list(getattr(peptides.Peptide(a_a), feature)()) for a_a in list(seq)] for seq in df[seqcol]]
    data2=[[s for j in k for s in j] for k in data1]

    # Retrieve features (X) and target values (y)
    X = pd.DataFrame(data2)

    # Combine the columns
    #df_comb = pd.concat([df[seqcol], X, df[ycol]],axis=1)
    if 'split' in df.columns:
        df_comb = pd.concat([df[seqcol], X, df[ycol], df['split']],axis=1)
    else:
        df_comb = pd.concat([df[seqcol], X, df[ycol]],axis=1)
    return df_comb


def main(args):
    df = pd.read_csv(args.inp_file)
    df_comp = compute_features(df, args.seqcol, args.ycol, args.feature)
    df_comp.to_csv(args.out_file, index=False)

msg = "Compute amino acid features from a given descriptor. Available descriptors: blosum_indices fasgai_vectors ms_whim_scores protfp_descriptors st_scales t_scales vhse_scale z_scales and many more (refer to peptides package in github: https://github.com/althonos/peptides.py)"
parser = argparse.ArgumentParser(description=msg)
# Adding optional argument (otherwise use default)
parser.add_argument("-i", "--inp_file", help = "Path to input CSV/JSON file containing sequence and label", type=str, required=True)
parser.add_argument("-o", "--out_file", help = "Path to output CSV/JSON to store the features", type=str, required=True)
parser.add_argument("-f", "--feature", help = "Descriptor to compute amino acid features", type=str, required=True)
parser.add_argument("-seqcol", "--seqcol", help = "Column describing the sequence", type=str, required=True)
parser.add_argument("-ycol", "--ycol", help = "Column describing the score/y values", type=str, required=True)


# Read arguments from command line
args = parser.parse_args()
main(args)

