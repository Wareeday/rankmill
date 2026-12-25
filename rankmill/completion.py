"""Generate shell completion scripts from the argparse parser."""

import argparse

SHELLS = ("bash", "zsh", "fish")


def _commands(parser):
    """Return (name, help, subparser) for every subcommand."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            helps = {item.dest: item.help or "" for item in action._choices_actions}
            return [
                (name, helps.get(name, ""), sub)
                for name, sub in action.choices.items()
            ]
    return []


def _options(parser):
    return [action for action in parser._actions if action.option_strings]


def _flags(parser):
    return " ".join(flag for action in _options(parser) for flag in action.option_strings)


def _values(parser):
    """Return the fixed choices of the positional arguments."""
    return " ".join(
        str(choice)
        for action in parser._actions
        if not action.option_strings
        and not isinstance(action, argparse._SubParsersAction)
        for choice in action.choices or ()
    )


def _value_options(parser):
    """Yield (flags, choices) for options that take a value."""
    for action in _options(parser):
        if action.nargs != 0:
            yield action.option_strings, " ".join(map(str, action.choices or ()))


def _bash(parser):
    lines = [
        "_rankmill() {",
        '    local cur prev cmd="" words="" i',
        "    cur=${COMP_WORDS[COMP_CWORD]}",
        "    prev=${COMP_WORDS[COMP_CWORD-1]}",
        "    COMPREPLY=()",
        "    for ((i = 1; i < COMP_CWORD; i++)); do",
        "        case ${COMP_WORDS[i]} in",
        "            -*) ;;",
        "            *) cmd=${COMP_WORDS[i]}; break ;;",
        "        esac",
        "    done",
        "    case $cmd in",
    ]
    names = " ".join(name for name, _, _ in _commands(parser))
    lines.append(f'        "") words="{names} {_flags(parser)}" ;;')
    for name, _, sub in _commands(parser):
        lines.append(f"        {name})")
        lines.append("            case $prev in")
        for flags, choices in _value_options(sub):
            # An empty reply makes "complete -o default" offer file names.
            action = f'words="{choices}"' if choices else "return"
            lines.append(f"                {'|'.join(flags)}) {action} ;;")
        lines.append("                *)")
        lines.append("                    case $cur in")
        lines.append(f'                        -*) words="{_flags(sub)}" ;;')
        lines.append(f'                        *) words="{_values(sub)}" ;;')
        lines.append("                    esac ;;")
        lines.append("            esac ;;")
    lines += [
        "    esac",
        '    COMPREPLY=($(compgen -W "$words" -- "$cur"))',
        "}",
        "complete -o default -F _rankmill rankmill",
    ]
    return "\n".join(lines) + "\n"


def _zsh_quote(text):
    return "'" + text.replace("'", "'\\''") + "'"


def _zsh(parser):
    lines = [
        "#compdef rankmill",
        "_rankmill() {",
        '    local cmd="" i',
        "    for ((i = 2; i < CURRENT; i++)); do",
        "        if [[ ${words[i]} != -* ]]; then cmd=${words[i]}; break; fi",
        "    done",
        "    case $cmd in",
        '        "")',
        "            if [[ $PREFIX == -* ]]; then",
        f"                compadd -- {_flags(parser)}",
        "            else",
        "                local -a commands=(",
    ]
    for name, text, _ in _commands(parser):
        lines.append(f"                    {_zsh_quote(f'{name}:{text}')}")
    lines += [
        "                )",
        "                _describe 'command' commands",
        "            fi ;;",
    ]
    for name, _, sub in _commands(parser):
        lines.append(f"        {name})")
        lines.append("            case ${words[CURRENT-1]} in")
        for flags, choices in _value_options(sub):
            action = f"compadd -- {choices}" if choices else "_files"
            lines.append(f"                {'|'.join(flags)}) {action} ;;")
        values = _values(sub)
        action = f"compadd -- {values}" if values else "_files"
        lines.append("                *)")
        lines.append("                    if [[ $PREFIX == -* ]]; then")
        lines.append(f"                        compadd -- {_flags(sub)}")
        lines.append("                    else")
        lines.append(f"                        {action}")
        lines.append("                    fi ;;")
        lines.append("            esac ;;")
    lines += [
        "    esac",
        "}",
        # Works both as an autoloaded fpath file and when sourced or eval'd.
        'if [[ $funcstack[1] == _rankmill ]]; then _rankmill "$@"; '
        "else compdef _rankmill rankmill; fi",
    ]
    return "\n".join(lines) + "\n"


def _fish_quote(text):
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _fish_option(condition, action):
    parts = [f"complete -c rankmill -n {_fish_quote(condition)}"]
    for flag in action.option_strings:
        if flag.startswith("--"):
            parts.append(f"-l {flag[2:]}")
        else:
            parts.append(f"-s {flag[1:]}")
    if action.nargs != 0:
        if action.choices:
            parts.append(f"-x -a {_fish_quote(' '.join(map(str, action.choices)))}")
        else:
            parts.append("-r")
    if action.help:
        parts.append(f"-d {_fish_quote(action.help)}")
    return " ".join(parts)


def _fish(parser):
    top = "__fish_use_subcommand"
    lines = [_fish_option(top, action) for action in _options(parser)]
    for name, text, sub in _commands(parser):
        lines.append(f"complete -c rankmill -n {top} -f -a {name} -d {_fish_quote(text)}")
        seen = f"__fish_seen_subcommand_from {name}"
        lines += [_fish_option(seen, action) for action in _options(sub)]
        if values := _values(sub):
            lines.append(
                f"complete -c rankmill -n {_fish_quote(seen)} -f -a {_fish_quote(values)}"
            )
    return "\n".join(lines) + "\n"


def completion_script(parser: argparse.ArgumentParser, shell: str) -> str:
    return {"bash": _bash, "zsh": _zsh, "fish": _fish}[shell](parser)
