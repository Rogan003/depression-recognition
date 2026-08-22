= Верификација и валидација
<verifikacija-i-validacija>

У овом поглављу биће презентовани резултати финалних, најбољих верзија истренираних модела. Затим ће ти резултати бити анализирани и упоређени, како би извукли закључке за овај рад.

Евалуација модела представља...

== Резултати евалуације акустичких модела

=== Традиционални модел (MFCC + алгоритми регресије)
Најбољи алгоритам регресије за овај модел испоставило се да је SVR. Најбољи пронађени хиперпараметри су следећи:
- C: 0.044186663960328984
- Epsilon: 0.4929888239799141
- Gamma: 0.0016904487901714307
- Kernel: linear

Резултати на CV:
- MAE: 4.9773
- RMSE: 6.2207
- Pearson: 0.0709

Резултати на тест скупу:
- MAE: 5.4012
- RMSE: 6.7264
- Pearson: 0.2415

На слици @fig:mfcc_predictions је приказан график предикција овог модела на тест скупу у односу на праве оцене.

#figure(
  image("../slike/traditional_best_model_predictions.png", width: 100%),
  caption: [График предикција традиционалног акустичког модела на тест скупу у односу на праве оцене],
) <fig:mfcc_predictions>

=== CNN
MAE: 4.8710 (+/- 0.4668)
RMSE: 6.1883 (+/- 0.4885)
Pearson correlation: 0.0507 (+/- 0.1525)

Test set: MAE: 5.6315, RMSE: 7.0762, Pearson: 0.1737
Image generated!

=== WAVLM
Best ML algo: SVR, params: {'C': np.float64(27.698758814632388), 'epsilon': np.float64(0.36139940157563444), 'gamma': 'auto', 'kernel': 'rbf'}
CV MAE: 4.4444, RMSE: 5.6411, Pearson: 0.3675

Test set: 5.2553   | 6.3563   | 0.3602
Image generated!

=== WAV2VEC2
Best ML algo: SVR, params: {'C': np.float64(0.0013202984757223258), 'epsilon': np.float64(0.41566372189098943), 'gamma': 'auto', 'kernel': 'linear'}
CV MAE: 4.7642, RMSE: 6.2152, Pearson: 0.1966

Test set: 5.7485   | 7.7825   | 0.1557
Image generated!

=== Hubert
Best ML algo: SVR, params: {'C': np.float64(27.698758814632388), 'epsilon': np.float64(0.36139940157563444), 'gamma': 'auto', 'kernel': 'rbf'}
CV MAE: 4.3454, RMSE: 5.5250, Pearson: 0.3792

Test set: 5.3032   | 6.4443   | 0.2955
Image generated!

=== Audeering
Best ML algo: ElasticNet, params: {'l1_ratio': np.float64(0.005522117123602399)}
CV MAE: 4.2266, RMSE: 5.1824, Pearson: 0.5206

Test set: 4.7642   | 6.0421   | 0.4106
Image generated!

=== Audeering Deep
Best ML algo: SVR, params: {'C': np.float64(1169.3706199417343), 'epsilon': np.float64(0.5991750191179311), 'gamma': 'scale', 'kernel': 'rbf'}
CV MAE: 4.0742, RMSE: 5.0078, Pearson: 0.5887

Test set: 5.6719   | 7.3465   | 0.2368
Image generated!

=== Transformer Pool
Nope
Test set: 4.6241   | 6.0437   | 0.4572
Image generated!

=== Emotion Windows
Best ML algo: ElasticNet, params: {'l1_ratio': np.float64(0.9699098521619943)}
CV MAE: 4.8569, RMSE: 5.9753, Pearson: 0.2322

Test set: 5.5084   | 6.8723   | 0.0831
Image generated!

== Резултати евалуације модела базираних на транскриптима

=== Traditional
Best ML algo: ElasticNet, params: {'alpha': np.float64(0.01718681741056405), 'l1_ratio': np.float64(0.9500619670508049)}
CV MAE: 4.3797, RMSE: 5.3557, Pearson: 0.4799

Test set: 4.9335   | 5.9550   | 0.4634
Image generated!

=== MPNET TFIDF
Best ML algo: ElasticNet, params: {'alpha': np.float64(3.1204808598131857), 'l1_ratio': np.float64(0.08413996499504883)}
CV MAE: 4.6381, RMSE: 5.7154, Pearson: 0.3592

Test set: 4.7725   | 5.8991   | 0.4139
Image generated!

=== Bert
Best ML algo: SVR, params: {'C': np.float64(0.014871107962317305), 'epsilon': np.float64(0.7732014643126158), 'gamma': 0.1, 'kernel': 'linear'}
CV MAE: 4.4072, RMSE: 5.5153, Pearson: 0.5028

Test set: 4.6183   | 5.9242   | 0.4955
Image generated!

=== Transformer
Best ML algo: SVR params: {'C': np.float64(0.014871107962317305), 'epsilon': np.float64(0.7732014643126158), 'gamma': 0.1, 'kernel': 'linear'}
CV MAE: 3.7686, RMSE: 4.7859, Pearson: 0.6217

Test set: 4.1509   | 5.3766   | 0.5546
Image generated!

=== Full Deep
Best ML algo: AttentionNet! 3.7476   | 4.8917   | 0.6057

Test set: 3.8030   | 5.3355   | 0.5912
Image generated!

=== Fine Tune
MAE:     4.1689
RMSE:    5.2343
Pearson: 0.4387

Test set: MAE:     4.6696
RMSE:    5.7447
Pearson: 0.5198
Image generated!

=== Emotion
Best ML algo: ElasticNet, params: {'alpha': np.float64(0.1636629193489449), 'l1_ratio': np.float64(0.980032575285477)}
CV MAE: 4.6123, RMSE: 5.6980, Pearson: 0.4040

Test set: 5.1954   | 6.1932   | 0.3327
Image generated!

=== Zero Shot
CV MAE: 5.5401, RMSE: 6.9074, Pearson: -0.0460

Test set:
MAE:     6.3774
RMSE:    7.8127
Pearson: -0.1535
Image generated!

== Интерпретација и поређење резултата

У циљу бољег разумевања резултата, прво ће бити искоментарисани, а затим биће упоређени са неким основама и познатим моделима из поглаља @specifikacija-zahteva.

Табела 1 садржи све резултате за акустичне моделе и транскрипт моделе на тест скупу.
Табела.
Коментари за све рез.

Табела 2 садржи најбоље резултате из овог рада и друге релевантне резултате на истом скупу података за поређење.
Табела.
Baseline (predict-the-mean) MAE on CV: 4.95
Baseline (predict-the-mean) MAE on Test: 5.43

Коментари на поређење са осталима.

== Остали коментари
