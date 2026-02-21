import pandas as pd
import numpy as np
import argparse, os 


def validate(prediction_file: str, label_file:str):
    prediction_df = pd.read_excel(prediction_file, header=None)
    true_df = pd.read_excel(label_file, header=None)
    # print(f"[Infor]: Number of label row: {len(true_df)}, and true label: {len(prediction_df)}")
    if len(prediction_df) != len(true_df): 
        print(f"[Error]: Length of true label and prediction file are not equal")
        exit(1)
    total_data = len(prediction_df)
    true_postive = 0
    for index_row in range(len(prediction_df)):
        pred_arr = np.asarray([prediction_df.iloc[index_row, index_column] for index_column in range(6)], dtype=np.uint16) 
        true_arr = np.asarray([true_df.iloc[index_row, index_column] for index_column in range(6)], dtype=np.uint16) 
        if (pred_arr==true_arr).all(): true_postive += 1 
    print(f"[Infor]: Accuracy: {true_postive/total_data}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction_file", type=str, default='pre.xlsx', help='Validatation file')
    parser.add_argument("--label_file", type=str, default='true.xlsx' , help="Label files")
    args = parser.parse_args()
    
    if not os.path.exists(args.prediction_file) or not os.path.exists(args.label_file):
        print(f"ERROR: {args.prediction_file} or {args.label_file} No such file or directory" )
        exit(1)
    ### use as function could call from other file 
    validate(args.prediction_file, args.label_file)

    
            

    
