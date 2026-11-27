import argparse
import warnings
import logging
import os

import numpy as np
import pandas as pd

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from utils.support_functions import transform_temp, transform_action, transform_solar, transform_outside_temp, \
    inverse_transform_temp, inverse_transform_action, transform_sensitivity
from utils.global_state_variables import MAX_TIME

from PhysNet_Heater import PhysNetHeater

warnings.filterwarnings('ignore')
logging.getLogger('lightning').setLevel(0)


def scale_inputs(x_inputs, depth):
    x = np.array(x_inputs, dtype=np.float64)
    x[:, 0] = x[:, 0] / MAX_TIME
    x[:, 1] = transform_temp(x[:, 1])
    x[:, 2:(2 + depth)] = transform_temp(x[:, 2:(2 + depth)])
    x[:, (2 + depth):(2 + 2 * depth)] = transform_action(x[:, (2 + depth):(2 + 2 * depth)])
    x[:, 2 + 2 * depth] = transform_action(x[:, 2 + 2 * depth])
    x[:, 3 + 2 * depth] = transform_solar(x[:, 3 + 2 * depth])
    x[:, 4 + 2 * depth] = transform_outside_temp(x[:, 4 + 2 * depth])
    x[:, 5 + 2 * depth] = transform_temp(x[:, 5 + 2 * depth])
    x[:, 6 + 2 * depth] = transform_sensitivity(x[:, 6 + 2 * depth])
    return x


def prepare_data(data):
    x_inputs = np.array(data['x_agg_k'], dtype=np.float64)
    y_labels = np.array(data['label_k'], dtype=np.float64)

    if x_inputs.shape[0] != y_labels.shape[0]:
        raise ValueError("Size of inputs and labels should be the same")

    depth = data.get('depth', (x_inputs.shape[1] - 7) // 2)
    x_inputs = scale_inputs(x_inputs, depth)

    y_labels[:, 0] = transform_temp(y_labels[:, 0])
    y_labels[:, 1] = transform_action(y_labels[:, 1])

    heater_ids = data.get('heater_id', None)
    if heater_ids is None or len(np.unique(heater_ids)) <= 1:
        return {"x_agg_k": x_inputs[0:-1],
                "label_k": y_labels[0:-1],
                "x_agg_k1": x_inputs[1:],
                "label_k1": y_labels[1:]
                }

    x_agg_k, label_k, x_agg_k1, label_k1 = [], [], [], []
    for heater_id in np.unique(heater_ids):
        idx = np.where(heater_ids == heater_id)[0]
        x_agg_k.append(x_inputs[idx[0:-1]])
        label_k.append(y_labels[idx[0:-1]])
        x_agg_k1.append(x_inputs[idx[1:]])
        label_k1.append(y_labels[idx[1:]])

    return {"x_agg_k": np.concatenate(x_agg_k),
            "label_k": np.concatenate(label_k),
            "x_agg_k1": np.concatenate(x_agg_k1),
            "label_k1": np.concatenate(label_k1)
            }


def load_model_data(csv_path, depth):
    df = pd.read_csv(csv_path)
    input_cols = ['Time', 'Current_State'] + [f'Prev_Temp_t-{lag}' for lag in range(1, depth + 1)] + \
        [f'Prev_Consumption_t-{lag}' for lag in range(1, depth + 1)] + \
        ['Current_Consumption', 'Solar', 'Outside_Air_Temperature', 'Temp_Setpoint', 'Temp_Sensitivity']
    label_cols = ['Next_State', 'Current_Consumption']
    return df[input_cols].to_numpy(dtype=np.float64), \
        df[label_cols].to_numpy(dtype=np.float64), df


def autoregressive_forecast(model, x_scaled, start, horizon, depth, delta_min=15):
    h2 = 2 * depth
    i_solar = 3 + h2
    i_ta    = 4 + h2
    i_sp    = 5 + h2
    i_se    = 6 + h2
    preds = np.zeros((horizon, 2))
    row = x_scaled[start].copy()
    for h in range(horizon):
        out = model.predict(row.reshape(1, -1))[0]
        preds[h, 0] = inverse_transform_temp(out[0:1])[0]
        preds[h, 1] = inverse_transform_action(out[1:2])[0]
        if h + 1 >= horizon:
            break
        new_row = row.copy()
        new_row[0] = ((row[0] * MAX_TIME + delta_min) % MAX_TIME) / MAX_TIME
        new_row[1] = out[0]
        new_row[2:2 + depth] = np.concatenate([row[1:2], row[2:2 + depth - 1]])
        new_row[2 + depth] = out[1]
        new_row[3 + depth:3 + 2 * depth] = np.concatenate(
            [row[2 + depth:3 + depth], row[3 + depth:3 + 2 * depth - 1]])
        new_row[i_solar] = x_scaled[start + h + 1, i_solar]
        new_row[i_ta]    = x_scaled[start + h + 1, i_ta]
        new_row[i_sp]    = x_scaled[start + h + 1, i_sp]
        new_row[i_se]    = x_scaled[start + h + 1, i_se]
        row = new_row
    return preds


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--depth', type=int, default=24,
                        help='Number of previous temperature steps (must match prepare_data.py)')
    parser.add_argument('--epochs', type=int, default=75)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--lambda-value', type=float, default=0.5)
    parser.add_argument('--action-loss-weight', type=float, default=10)
    parser.add_argument('--burst-weight', type=float, default=20,
                        help='Extra loss weight on rows where the heater actually fires '
                             '(u > burst_threshold_w). 0 disables re-weighting.')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--train-data', default=os.path.join('data', 'Heater_Training.csv'))
    parser.add_argument('--test-data', default=os.path.join('data', 'Heater_Test.csv'))
    parser.add_argument('--checkpoint', default=os.path.join('lightning_logs', 'heater_physnet'))
    parser.add_argument('--all-data', default=None,
                        help='CSV containing ALL samples (no split). If set, the model is trained '
                             'on this file and the autoregressive forecast is evaluated on it.')
    parser.add_argument('--forecast-horizon', type=int, default=96)
    parser.add_argument('--forecast-start', type=int, default=-1,
                        help='Starting row index of the autoregressive forecast '
                             '(-1 = the last window that covers the whole horizon)')
    args = parser.parse_args()

    depth = args.depth
    network_param = {
        'lr': args.lr,
        'batch_size': args.batch_size,
        'lambda_value': args.lambda_value,
        'action_loss_weight': args.action_loss_weight,
        'burst_weight': args.burst_weight,
        'delta_t': 15 * 60,
        'physics_init': {'c11': 2.0e-05, 'c12': 1.7e-05, 'c21': 4.0e-06, 'c22': 4.0e-06,
                         'b1': 8.0e-07, 'd11': 4e-08, 'd12': 4e-08, 'd13': 2.0e-07,
                         'd21': 2.5e-09, 'd22': 2.5e-09, 'd23': 0.0},
        'encoding_network': {'input_size': 2 * depth,
                             'fc': [64] * 2,
                             'output_size': 1,
                             'activation': 'tanh',
                             'dropout_rate': 0.01},
        'mdp_network': {'input_size': 8,
                        'fc': [128] * 1,
                        'output_size': 2,
                        'activation': 'tanh',
                        'dropout_rate': 0.05}
    }

    train_csv = args.all_data if args.all_data is not None else args.train_data
    x_main, y_main, train_df = load_model_data(train_csv, depth)
    input_data_dict = {'x_agg_k': x_main,
                       'label_k': y_main,
                       'depth': depth,
                       'heater_id': train_df['heater_id'].to_numpy()}

    training_data_dict = prepare_data(input_data_dict)
    torch.manual_seed(seed=args.seed)
    model_instance = PhysNetHeater(network_param)

    model_instance.add_training_data(training_data_dict)

    checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoint,
        filename='heater-{epoch:02d}-{loss:.4f}',
        save_top_k=1,
        monitor='loss',
        mode='min',
        auto_insert_metric_name=False)

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        min_epochs=1,
        accelerator="cpu",
        devices=1,
        callbacks=[checkpoint_callback],
    )
    trainer.fit(model_instance)
    if args.all_data is None:
        x_test, y_test, test_df = load_model_data(args.test_data, depth)
        test_data_dict = prepare_data({'x_agg_k': x_test.copy(),
                                       'label_k': y_test.copy(),
                                       'depth': depth,
                                       'heater_id': test_df['heater_id'].to_numpy()})

        predictions = model_instance.predict(test_data_dict['x_agg_k'])
        pred_temp = inverse_transform_temp(predictions[:, 0:1])
        pred_consumption = inverse_transform_action(predictions[:, 1:2])

        true_temp = inverse_transform_temp(test_data_dict['label_k'][:, 0:1])
        true_consumption = inverse_transform_action(test_data_dict['label_k'][:, 1:2])

        temp_rmse = float(np.sqrt(np.mean((pred_temp - true_temp) ** 2)))
        consumption_rmse = float(np.sqrt(np.mean((pred_consumption - true_consumption) ** 2)))

        print(f"\nTest RMSE  - temperature  : {temp_rmse:.4f} degC")
        print(f"Test RMSE  - consumption  : {consumption_rmse:.2f} W")

        pred_out = test_df.iloc[:predictions.shape[0]].copy().reset_index(drop=True)
        pred_out['Pred_Next_State'] = pred_temp.flatten()
        pred_out['Pred_Next_Consumption'] = pred_consumption.flatten()
        predictions_path = os.path.join('data', 'Heater_Test_predictions.csv')
        pred_out.to_csv(predictions_path, index=False)
        print(f"Predictions saved to {predictions_path}")
    if args.all_data is not None:
        x_scaled = scale_inputs(x_main, depth)
        n = x_scaled.shape[0]
        horizon = args.forecast_horizon
        start = args.forecast_start
        if start < 0 or start + horizon + 1 > n:
            start = n - horizon - 1
        print(f"\nAutoregressive forecast: start={start}, horizon={horizon} "
              f"(train set rows in {args.all_data})")

        preds = autoregressive_forecast(model_instance, x_scaled, start, horizon, depth)
        real_temp = y_main[start:start + horizon, 0]
        real_conso = y_main[start:start + horizon, 1]

        err_t = preds[:, 0] - real_temp
        err_c = preds[:, 1] - real_conso
        rmse_t = float(np.sqrt(np.mean(err_t ** 2)))
        rmse_c = float(np.sqrt(np.mean(err_c ** 2)))
        rmse_t_half = float(np.sqrt(np.mean(err_t[:horizon // 2] ** 2)))
        rmse_t_end = float(np.sqrt(np.mean(err_t[horizon // 2:] ** 2)))

        print(f"AR RMSE  - temperature   : {rmse_t:.4f} degC   (1st half {rmse_t_half:.4f} / 2nd half {rmse_t_end:.4f})")
        print(f"AR RMSE  - consumption   : {rmse_c:.2f} W")

        forecast_out = pd.DataFrame({
            'step': np.arange(1, horizon + 1),
            'real_temp': real_temp,
            'pred_temp': preds[:, 0],
            'temp_error': err_t,
            'real_consumption': real_conso,
            'pred_consumption': preds[:, 1],
            'consumption_error': err_c,
        })
        forecast_path = os.path.join('data', 'Heater_AR_forecast.csv')
        forecast_out.to_csv(forecast_path, index=False)
        print(f"Forecast vs reality saved to {forecast_path}")

        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
            x_ax = np.arange(1, horizon + 1)
            setpoint = x_main[start:start + horizon, 5 + 2 * depth]
            sensitivity = x_main[start:start + horizon, 6 + 2 * depth]
            ax1.fill_between(x_ax, setpoint - sensitivity, setpoint + sensitivity,
                             color='green', alpha=0.15, label="setpoint +/- sensitivity")
            ax1.plot(x_ax, setpoint, 'g-', linewidth=1.5, label='temp_setpoint')
            ax1.plot(x_ax, real_temp, 'b-', label='real temp')
            ax1.plot(x_ax, preds[:, 0], 'r--', label='AR predicted temp')
            ax1.set_ylabel('degC'); ax1.legend(); ax1.grid(alpha=0.3)
            ax2.plot(x_ax, real_conso, 'b-', label='real consumption')
            ax2.plot(x_ax, preds[:, 1], 'r--', label='AR predicted consumption')
            ax2.set_ylabel('W'); ax2.set_xlabel('step (+1)'); ax2.legend(); ax2.grid(alpha=0.3)
            fig.tight_layout()
            plot_path = os.path.join('data', 'Heater_AR_forecast.png')
            fig.savefig(plot_path, dpi=120)
            print(f"Plot saved to {plot_path}")
        except ImportError:
            print("(matplotlib not available, plot skipped)")
