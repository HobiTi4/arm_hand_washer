# claude-sync

Гілка для перенесення робочого стану Claude Code з одного ноутбука на інший. Коду проєкту тут немає.

| Файл | Що це |
|---|---|
| `settings.local.json` | Особисті правила доступів Claude для цього репозиторію (`.claude/settings.local.json`) |
| `memory/` | Пам'ять Claude про проєкт і ваші домовленості |
| `SESSION_NOTES.md` | Що зроблено й що відкрито на кінець сесії |
| `restore.sh` | Розкладає все це на новій машині |

## Як підхопити роботу на іншому ноутбуці

```bash
git clone https://github.com/HobiTi4/arm_hand_washer.git && cd arm_hand_washer
git switch setup-dev-environment            # або main після злиття PR
git worktree add ../claude-sync claude-sync
../claude-sync/restore.sh "$PWD"
```

Потім запустіть Claude Code у теці репозиторію й попросіть прочитати `../claude-sync/SESSION_NOTES.md`.

Чого тут немає:
- `.env` з токеном GitHub — його треба створити на новому ноутбуці самому;
- глобальні налаштування `~/.claude/settings.json`;
- транскрипти сесій: репозиторій публічний.

Щоб відновити саму розмову (`claude --resume`), перенесіть файл сесії `~/.claude/projects/<шлях-до-репо>/<id>.jsonl` приватно, наприклад флешкою або через scp, у таку саму теку на новому ноутбуці.
