import json
import numpy as np
import tensorflow.compat.v1 as tf
import matplotlib.pyplot as plt


from myutil_india import (
    get_split_idx,
    generate_time_slices,
    part_data_time_slice
)

from gcn.inits import glorot, zeros

tf.disable_eager_execution()

def normalize_adj(adj, symmetric=True): ## balance the adjacency matrix and it needed diagonal as 1
    '''
    Input Arguments:
    @adj: adjacency matrix with self connection (value 1 for diaganal elements)
    @symmetric: whether do symmetric normalization
    Return:
    Normalized adjacency matrix, if symmetric is True, return D^{-1/2}AD^{-1/2}, else return D^{-1}A
    '''
    if symmetric:
        d = np.diag(np.power(np.array(adj.sum(1)), -0.5).flatten(), 0)
        a_norm = adj.dot(d).transpose().dot(d)
    else:
        d = np.diag(np.power(np.array(adj.sum(1)), -1).flatten(), 0)
        print("\n"+"="*70)
        print("DEGREE MATRIX D^(-1/2)")
        print("="*70)

        print(d[:5,:5])

        a_norm = d.dot(adj)
        print("\n"+"="*70)
        print("NORMALIZED MATRIX")
        print("="*70)

        print(a_norm[:5,:5])
    return a_norm

def preprocess_adj(adj, symmetric=True):

    print("\n"+"="*70)
    print("ORIGINAL ADJACENCY MATRIX")
    print("="*70)

    print(adj[:5,:5])

    # Add self loops

    adj = adj + np.eye(adj.shape[0])

    print("\n"+"="*70)
    print("SELF LOOP ADDED")
    print("="*70)

    print(adj[:5,:5])

    # Normalize

    adj = normalize_adj(adj, symmetric)
    

    print("\n"+"="*70)
    print("NORMALIZED ADJACENCY")
    print("="*70)

    print(adj[:5,:5])

    return adj


def get_data(ratios, interested_clocks, prior_days, prior_hours, usesample=True):


    print(">>>>>>>>>>>> INSIDE GET_DATA <<<<<<<<<<<<")
    

    import pandas as pd

    import pandas as pd
    import scipy.sparse as sparse

    whole_data=np.load('Sample_input_india.npy')
    print("="*50)
    print("WHOLE DATA")
    print("="*50)
    print("Shape:", whole_data.shape)

    print("\nHour1 Area1:")
    print(whole_data[0,0,:])

    print("\nHour1 Area2:")
    print(whole_data[0,1,:])

    print("\nFirst 3 Areas of Hour1:")
    print(whole_data[0,:3,:])

    print("\nArea1 First 5 Hours:")
    print(whole_data[:5,0,:])

    print("="*50)
    sample_segments_filter=np.arange(whole_data.shape[1]) ## we took all nodes as samples as no no nodes is 50 only so downsapling is not needed

    
    whole_data = whole_data[:, sample_segments_filter]  # label idx should be 0 or 2, 0 is demand, 2 is pickup prob
    x = whole_data[:-1]   #remove the last timestamp as we need to predict for next timestep in Y

    y_demand = whole_data[1:, :, 0]  
    y_supply = whole_data[1:, :, 1]
    y_pickup_prob = whole_data[1:, :, 2]
    y = y_pickup_prob

    T, N, D = x.shape

    # Load India adjacency matrix
    adjs = pd.read_csv("Adjacency_matrix.csv",index_col=0).values.astype(float)


    adjs = preprocess_adj(adjs)  # Preprocess adjacency matrix
    

  
    # Split data

    train_idx, val_idx, test_idx = get_split_idx(round(T / 24), ratios)

# Generate time slices
    train_day_slices, train_hour_slices = generate_time_slices(T, prior_days, prior_hours,interested_clocks,train_idx[0], train_idx[1])
    val_day_slices, val_hour_slices = generate_time_slices(T, prior_days, prior_hours,interested_clocks,val_idx[0], val_idx[1])
    test_day_slices, test_hour_slices = generate_time_slices(T, prior_days, prior_hours,interested_clocks,test_idx[0], test_idx[1])
    print("\n"+"="*70)
    print("TIME WINDOW GENERATION PROOF")
    print("="*70)

    for sample in [0,1]:

     print("\nSample:", sample)

     print("Day History Indices:")
     print(train_day_slices[sample])

     print()

     print("Hour History Indices:")
     print(train_hour_slices[sample])

     print()

    target = train_hour_slices[sample][-1] + 1

    print("Target Hour:")
    print(target)

    print("-"*70)

# Create training tensors
    train_x_day, _ = part_data_time_slice(train_day_slices,x,y)
    train_x_hour, train_y = part_data_time_slice(train_hour_slices,x,y)

# Validation
    val_x_day, _ = part_data_time_slice(val_day_slices,x,y)
    val_x_hour, val_y = part_data_time_slice(val_hour_slices,x,y)

# Testing
    test_x_day, _ = part_data_time_slice(test_day_slices,x,y)
    test_x_hour, test_y = part_data_time_slice(test_hour_slices,x,y)
                                                                    
    return {
    'T': T,
    'N': N,
    'D': D,

    'train_x_day': train_x_day,
    'train_x_hour': train_x_hour,
    'train_y': train_y,

    'val_x_day': val_x_day,
    'val_x_hour': val_x_hour,
    'val_y': val_y,

    'test_x_day': test_x_day,
    'test_x_hour': test_x_hour,
    'test_y': test_y,

    'adj': adjs
}
# verifying the get_data function
'''data = get_data(
    (.65, 0.1, 0.25),
    list(range(24)),
    3,
    4
)

print(data['train_x_day'].shape)
print(data['train_x_hour'].shape)
print(data['train_y'].shape)

print(data['adj'].shape) '''

class GCNLSTM_SPLIT(object):
    '''
    Graph Convolution LSTM with separate Graph Convolution layer and LSTM layer for prior days and prior hours.
    '''
    def __init__(self, N, n_days, n_hours, input_dim, days_gc_dims, hours_gc_dims, days_lstm_dims,
                 hours_lstm_dims, dense_dims, learning_rate=0.01, dropout=.2, act=tf.nn.relu):
        self.N = N
        self.n_days = n_days
        self.n_hours = n_hours
        self.input_dim = input_dim
        self.days_gc_dims = days_gc_dims
        self.hours_gc_dims = hours_gc_dims
        self.days_lstm_dims = days_lstm_dims
        self.hours_lstm_dims = hours_lstm_dims
        self.dense_dims = dense_dims
        self.learning_rate = learning_rate

        self.var = dict()
        self.placeholders = dict()

        # B/T/N/D
        self.input_days = tf.placeholder(tf.float32, shape=(None, n_days, N, input_dim), name='input_days')
        self.input_hours = tf.placeholder(tf.float32, shape=(None, n_hours, N, input_dim), name='input_hours')

        # N/N
        self.support = tf.placeholder(tf.float32,
                                      shape=(N, N),
                                      name='support')
        # self.support = tf.sparse_placeholder(tf.float32)
        # B/T/DW
        # N/
        self.label = tf.placeholder(tf.float32, shape=(None, N), name='label')

        last_dim = input_dim
        days_gc_weights, days_gc_biases = [], []
        for i, gc_dim in enumerate(days_gc_dims):
            days_gc_weights.append(glorot((last_dim, gc_dim), name='days_gc_weight_%d' % i))
            days_gc_biases.append(zeros([gc_dim], name='days_gc_bias_%d' % i))
            last_dim = gc_dim
        self.var['days_gc_weights'] = days_gc_weights
        self.var['days_gc_biases'] = days_gc_biases

        last_dim = input_dim
        hours_gc_weights, hours_gc_biases = [], []
        for i, gc_dim in enumerate(hours_gc_dims):
            hours_gc_weights.append(glorot((last_dim, gc_dim), name='hours_gc_weight_%d' % i))
            hours_gc_biases.append(zeros([gc_dim], name='hours_gc_bias_%d' % i))
            last_dim = gc_dim
        self.var['hours_gc_weights'] = hours_gc_weights
        self.var['hours_gc_biases'] = hours_gc_biases

        last_dim = days_lstm_dims[-1] + hours_lstm_dims[-1]
        dense_weights = []
        dense_biases = []
        for i, dense_dim in enumerate(dense_dims):
            dense_weights.append(glorot((last_dim, dense_dim), name='dense_weight_%d' % i))
            dense_biases.append(zeros([dense_dim], name='dense_bias_%d' % i))
            last_dim = dense_dim
        self.var['dense_weights'] = dense_weights
        self.var['dense_biases'] = dense_biases

        self.dropout = dropout

        # self.train_op = None
        # self.output = None
        # self.loss = None
        # self.optimizer = None
        self.act = act

        self._build()

    def graph_conv(self, weights, biases, gc_input, prefix):

      for i, (gc_weight, gc_bias) in enumerate(zip(weights, biases)):

        gc_input = tf.nn.dropout(gc_input, rate=self.dropout)

        # Input to layer
        if prefix == "days":
            setattr(self, f"days_input_{i}", gc_input)

        # XW
        pre_sup = tf.tensordot(
            gc_input, gc_weight,
            axes=1,
            name='%s_pre_sup_%d' % (prefix, i)
        )

        if prefix == "days":
            setattr(self, f"days_xw_{i}", pre_sup)

        # AXW
        supports = tf.tensordot(
            self.support,
            pre_sup,
            axes=[[1],[2]],
            name='%s_supports_%d' % (prefix, i)
        )

        if prefix == "days":
            setattr(self, f"days_axw_{i}", supports)

        # AXW+b
        gc_output = tf.transpose(supports, [1,2,0,3])
        gc_output = gc_output + gc_bias

        if prefix == "days":
            setattr(self, f"days_linear_{i}", gc_output)

            if prefix == "days" and i == 0:
             self.pre_sup_debug = pre_sup
            self.supports_debug = supports
            self.gc_output_debug = gc_output

        # ReLU
        gc_output = self.act(gc_output)

        if prefix == "days":
            setattr(self, f"days_relu_{i}", gc_output)

        gc_input = gc_output

        return gc_output
    
    

    
    def _build(self):
        '''
        Building GCN LSTM split model.
        '''
        from tensorflow.compat.v1.nn.rnn_cell import LSTMCell

        # x = tf.nn.dropout(x, 1 - self.dropout)
        self.mode = tf.placeholder(tf.string, name='mode')

        # B/T/N/GD
        gc_output_days = self.graph_conv(self.var['days_gc_weights'], self.var['days_gc_biases'], self.input_days,
                                         'days')
        gc_output_hours = self.graph_conv(self.var['hours_gc_weights'], self.var['hours_gc_biases'], self.input_hours,
                                          'hours')
        

        self.gc_output_days = gc_output_days
        self.gc_output_hours = gc_output_hours
        print("\n"+"="*70)
        print("GCN OUTPUT")
        print("="*70)

        print(gc_output_days.shape)
        print(gc_output_hours.shape)

        # B/T/N/DW

        lstm_input_days = gc_output_days
        lstm_input_hours = gc_output_hours

        # B/T/N/GD -> B/N/T/GD
        lstm_input_days = tf.transpose(lstm_input_days, (0, 2, 1, 3))
        lstm_input_days = tf.reshape(lstm_input_days, (-1, self.n_days, self.days_gc_dims[-1] ))




        print("\n"+"="*70)
        print("TRANSPOSE + RESHAPE")
        print("="*70)

        print(lstm_input_days.shape)
        

        
        # B/T/N/GD -> B/N/T/GD
        lstm_input_hours = tf.transpose(lstm_input_hours, (0, 2, 1, 3))
        lstm_input_hours = tf.reshape(lstm_input_hours, (-1, self.n_hours, self.hours_gc_dims[-1] ))
        print(lstm_input_hours.shape)

        for i, unit in enumerate(self.days_lstm_dims):
            lstm_output_days, state = tf.nn.dynamic_rnn(
                LSTMCell(unit, name='days_lstm_cell_%d' % i), lstm_input_days, dtype=tf.float32,
                scope='days_rnn_%d' % i)
            lstm_input_days = lstm_output_days
        lstm_out_days = lstm_output_days[:, -1]
        self.lstm_day_debug = lstm_out_days
        

        for i, unit in enumerate(self.hours_lstm_dims):
            lstm_output_hours, state = tf.nn.dynamic_rnn(
                LSTMCell(unit, name='hours_lstm_cell_%d' % i), lstm_input_hours, dtype=tf.float32,
                scope='hours_rnn_%d' % i)
            lstm_input_hours = lstm_output_hours
        lstm_out_hours = lstm_output_hours[:, -1]
        self.lstm_hour_debug = lstm_out_hours


        print("\n"+"="*70)
        print("LSTM OUTPUT")
        print("="*70)

        print(lstm_out_days.shape)
        print(lstm_out_hours.shape)

        lstm_out = tf.concat([lstm_out_days, lstm_out_hours], axis=-1)
        self.concat_output = lstm_out
        print("\n"+"="*70)
        print("CONCAT OUTPUT")
        print("="*70)

        print(lstm_out.shape)
        # BN/U -> B/N/U
        dense_input = tf.reshape(lstm_out, (-1, self.N, self.days_lstm_dims[-1] + self.hours_lstm_dims[-1]))
        self.dense_input_layer = dense_input
        print("\n"+"="*70)
        print("DENSE INPUT")
        print("="*70)

        print(dense_input.shape)

        for i, (dense_weight, dense_bias) in enumerate(
                zip(self.var['dense_weights'][:-1], self.var['dense_biases'][:-1])):
            dense_output = tf.tensordot(dense_input, dense_weight, axes=1)
            dense_output = self.act(dense_output + dense_bias)
            print("\nDense Layer",i+1)

            print(dense_output.shape)
            dense_input = dense_output

        dense_output = tf.tensordot(dense_input, self.var['dense_weights'][-1], axes=1)
        dense_output += self.var['dense_biases'][-1]

        self.output = tf.reshape(dense_output, (-1, self.N))
        self.final_dense = dense_output
        print("\n"+"="*70)
        print("FINAL OUTPUT")
        print("="*70)

        print(self.output.shape)

        self.loss = tf.losses.mean_squared_error(self.label, self.output)

        self.optimizer = tf.train.RMSPropOptimizer(self.learning_rate)

        self.train_op = self.optimizer.minimize(self.loss)

        self.mae = tf.metrics.mean_absolute_error(self.label, self.output)



def construct_feed_dict(model, X_input_days, X_input_hours,  y, adj, mode):
    d = {
        model.input_days: X_input_days,
        model.input_hours: X_input_hours,
        model.label: y,
        model.support: adj,
        model.mode: mode,
        
    }
    return d   


def train_test(model, data, flags):
    '''
    train GCNLSTMSplit model, and test on test data.
    '''
    saver = tf.train.Saver()

    with tf.Session() as sess:

        sess.run(tf.global_variables_initializer())
        print("\n" + "="*60)
        print("GCN WEIGHTS")
        print("="*60)

        days_w = sess.run(model.var['days_gc_weights'][0])
        hours_w = sess.run(model.var['hours_gc_weights'][0])

        print("\nDays GCN Weight W:")
        print(days_w)

        print("\nHours GCN Weight W:")
        print(hours_w)

        val_dict = construct_feed_dict(model, data['val_x_day'], data['val_x_hour'], data['val_y'], data['adj'], 'val')

        test_dict = construct_feed_dict(model, data['test_x_day'], data['test_x_hour'], data['test_y'], data['adj'], 'test')

        train_dict = construct_feed_dict(model, data['train_x_day'], data['train_x_hour'],  data['train_y'], data['adj'], 'train')
        print(data['train_x_day'].shape)
        print(data['train_x_hour'].shape)
        print("\n" + "="*60)
        print("INPUT X")
        print("="*60)

        print(data['train_x_day'][0,0,0,:])
        xw = sess.run(
        model.pre_sup_debug,
        feed_dict=train_dict
           )

        print("\n" + "="*60)
        print("XW")
        print("="*60)

        print(xw[0,0,0,:])

        print("\n" + "="*60)
        print("ADJACENCY MATRIX A")
        print("="*60)

        print(data['adj'][:5,:5])
        axw = sess.run(
        model.supports_debug,
        feed_dict=train_dict
       )

        print("\n" + "="*60)
        print("AXW")
        print("="*60)

        print(axw[0,0,0,:])


        gcn = sess.run(
        model.gc_output_debug,
        feed_dict=train_dict
         )
        print(gcn.shape)

        day_lstm = sess.run(model.lstm_day_debug,feed_dict=train_dict)
        print("\n"+"="*60)
        print("DAY LSTM EXAMPLE")
        print("="*60)

        print(day_lstm[0])

        hour_lstm = sess.run(model.lstm_hour_debug,feed_dict=train_dict)
        print("\n"+"="*60)
        print("HOUR LSTM EXAMPLE")
        print("="*60)

        print(hour_lstm[0])


        concat = sess.run(model.concat_output,feed_dict=train_dict)
        print("\n"+"="*60)
        print("CONCAT EXAMPLE")
        print("="*60)

        print(concat[0])

        dense = sess.run(model.dense_input_layer,feed_dict=train_dict)

        print("\n"+"="*60)
        print("DENSE INPUT EXAMPLE")
        print("="*60)

        print(dense[0,0,:])


        final_dense = sess.run(model.final_dense,feed_dict=train_dict)
        print("\n"+"="*60)
        print("FINAL DENSE EXAMPLE")
        print("="*60)

        print(final_dense[0,0,:])

        out = sess.run(model.output,feed_dict=train_dict)
        print("\n"+"="*60)
        print("FINAL PREDICTION")
        print("="*60)

        print(out[0,:5])
        

        val_losses = []

        train_losses = []

        for step in range(flags.epochs):

            train_loss, _ = sess.run([model.loss, model.train_op], train_dict)

            train_losses.append(train_loss)

            val_loss = sess.run(model.loss, val_dict)

            val_losses.append(val_loss)

            print('training step', step, 'training loss', train_loss, 'validation loss', val_loss)

            if len(val_losses) > flags.early_stopping and np.mean(val_losses[-flags.early_stopping:]) < val_loss:
                print('optimization complete')
                break
            elif len(val_losses) > flags.early_stopping:
                print('early stop mean loss {:.5f}'.format(np.mean(val_losses[-flags.early_stopping:])))

        output = sess.run(model.output, test_dict)
        day_lstm=sess.run(model.lstm_day_debug, feed_dict=train_dict )

        print("\n"+"="*60)
        print("DAY LSTM OUTPUT")
        print("="*60)

        print(day_lstm[0])



        hour_lstm=sess.run(model.lstm_hour_debug,feed_dict=train_dict)
        print("\n"+"="*60)
        print("HOUR LSTM OUTPUT")
        print("="*60)

        print(hour_lstm[0])


        concat_out=sess.run(model.concat_output,feed_dict=train_dict)
        print("\n"+"="*60)
        print("CONCAT OUTPUT")
        print("="*60)

        print(concat_out[0])

        dense_in=sess.run(model.dense_input_layer,feed_dict=train_dict)
        print("\n"+"="*60)
        print("DENSE INPUT")
        print("="*60)

        print(dense_in[0,0,:])


        '''dense_hidden=sess.run(model.dense_hidden_debug,feed_dict=train_dict)
        print("\n"+"="*60)
        print("DENSE HIDDEN")
        print("="*60)

        print(dense_hidden[0,0,:])'''

        '''final_out=sess.run(model.output_debug,feed_dict=train_dict)

        print("\n"+"="*60)
        print("FINAL OUTPUT")
        print("="*60)

        print(final_out[0,:5])'''

        import os
        
# Create results folder if it doesn't exist
        os.makedirs("results", exist_ok=True)

        plt.figure(figsize=(8,5))

        plt.plot(train_losses,
         linewidth=2.5,
         label="Training Loss")

        plt.plot(val_losses,
         linewidth=2.5,
         label="Validation Loss")

        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.title("Training and Validation Loss", fontsize=14, fontweight='bold')

        plt.legend(fontsize=11)

        plt.grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig("results/loss_curve.png", dpi=300)

        plt.show()
        pred = np.clip(output, 0, 1)
        import pandas as pd
        

# Save predictions
        pred_df = pd.DataFrame(pred)

        pred_df.to_csv("results/gcn_lstm_predictions.csv",index=False)

        print("\n"+"="*60)
        print("GCN-LSTM PREDICTIONS SAVED")
        print("="*60)
        print("Shape:", pred.shape)
        print("Saved to: results/gcn_lstm_predictions.csv")

        from sklearn.metrics import mean_absolute_error
        label = test_dict[model.label]
        test_mae = mean_absolute_error(label, pred)
        print("\n"+"="*60)
        print("HISTORICAL MEAN BASELINE")
        print("="*60)

# Mean pickup probability of each region
        historical_mean = np.mean(data['train_y'], axis=0)

# Predict same average for every test sample
        hm_pred = np.tile(historical_mean,(data['test_y'].shape[0], 1)  )

# Calculate MAE
        hm_mae = mean_absolute_error(data['test_y'],hm_pred)

        print("Historical Mean MAE:", hm_mae)
        import csv, os
        os.makedirs("results", exist_ok=True)
        baseline_path = "results/baseline_comparison.csv"
        write_header = not os.path.exists(baseline_path)
        with open(baseline_path, "a", newline="") as f:
         writer = csv.writer(f)
        if write_header:
         writer.writerow(["model", "mae"])
         writer.writerow(["historical_mean", hm_mae])
        writer.writerow(["gcn_lstm", test_mae])
        print("GCN-LSTM MAE:", test_mae)

        return pred, label, test_mae, train_losses, val_losses, (label.min(), label.max()), (pred.min(), pred.max())



if __name__ == '__main__':
    # Settings
    from myutil_india import dump_summary
    from myutil_india import file_base_name, file_time_stamp
    from argparse import ArgumentParser

    def numeric_list_parser(s):
        return [int(i) for i in s.split('/')]

    parser = ArgumentParser()
    parser.add_argument('-l', '--learning_rate', type=float, default=0.01)
    parser.add_argument('-p', '--dropout', type=float, default=0.1)
    parser.add_argument('-e', '--epochs', type=int, default=400)
    parser.add_argument('-s', '--early_stopping', type=int, default=10)
    parser.add_argument('-g', '--gc_dims', type=numeric_list_parser, default=[16, 16])
    parser.add_argument('-u', '--lstm_dims', type=numeric_list_parser, default=[8, 8])
    parser.add_argument('-d', '--dense_dims', type=numeric_list_parser, default=[4, 1])
    parser.add_argument('-a', '--prior_days', type=int, default=3)
    parser.add_argument('-o', '--prior_hours', type=int, default=4)
    parser.add_argument('-c', '--interested_clocks', type=numeric_list_parser, default=list(range(24)))
    parser.add_argument('-m', '--usesample', type=int, choices=[0, 1], default=1)

    args = parser.parse_args()

    prior_days = args.prior_days
    prior_hours = args.prior_hours

    data = get_data((.65, .1, .25), args.interested_clocks, prior_days, prior_hours, args.usesample==1)

    N, D = data['N'], data['D']

    gc_dims = args.gc_dims
    #
    lstm_dims = args.lstm_dims
    #
    dense_dims = args.dense_dims

    regressor = GCNLSTM_SPLIT(N, prior_days, prior_hours, D, gc_dims, gc_dims, lstm_dims, lstm_dims,
                              dense_dims)

    predicted, label, mae, train_losses, val_losses, label_range, pred_range = train_test(regressor, data, args)

    timpstamp, model_name, model_time_str = file_time_stamp(__file__)

    columns = ['date', 'net_size', 'interested_clocks', 'prior_days', 'prior_hours', 'learning_rate', 'dropout', 'gc_dims', 'lstm_dims', 'dense_dims',
               'label_range', 'range', 'mae']

    result = [timpstamp, N, args.interested_clocks, prior_days, prior_hours, args.learning_rate, args.dropout, gc_dims, lstm_dims, dense_dims, label_range,
              pred_range, mae]

    dump_summary('results/summary_result_of_{}.csv'.format(model_name), result, cols=columns, add_date=False)
