# Изменённые скрипты обучения

Каждый файл отличается от базового [`train.py`](../train.py) одной строкой. Чтобы повторить эксперимент без замены исходного файла, запустите нужный модуль из корня репозитория по [инструкции в отчёте](../README.md#обучение-с-нуля).

| Файл | Изменение |
|---|---|
| [`train_box_target_strong.py`](train_box_target_strong.py) | `env_cfg.reward_config.scales.box_target = 40.0` |
| [`train_qpos_strong.py`](train_qpos_strong.py) | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` |
| [`train_lr_1e4.py`](train_lr_1e4.py) | `cfg_dict["algorithm"]["learning_rate"] = 0.0001` |

### Команды исходных запусков

Во время экспериментов каждый вариант по очереди заменял `train.py` в корне репозитория. Аргумент `--exp_name` задаёт имя каталога для результатов. Сам по себе он не меняет параметры обучения.

| Вариант `train.py` | Команда |
|---|---|
| `box_target_strong` | `python train.py --exp_name box_target_strong --device cpu` |
| `qpos_strong` | `python train.py --exp_name qpos_strong --device cpu` |
| `lr_1e4` | `python train.py --exp_name lr_1e4 --device cpu` |
