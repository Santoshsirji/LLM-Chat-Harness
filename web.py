import asyncio
from queue import Empty
from nicegui import ui, run
from chat import ChatSession, split_reply


def root():
    sessions = {'Chat 1': ChatSession()}
    current = 'Chat 1'
    busy = False
    options = {'thinking': False, 'selective': False}

    ui.add_head_html('''
    <style>
        body { background: #fff; color: #242424; font-family: Arial, sans-serif; }
        .q-drawer { background: #f9f9f9 !important; border-right: 1px solid #eee; }
        .q-header, .q-footer { background: white !important; color: #333 !important; }
        .user-message { background: #f4f4f4; border-radius: 22px; padding: 12px 20px;
            max-width: 75%; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 15px; }
        .assistant-message { width: 100%; min-width: 0; line-height: 1.75;
            font-size: 15px; overflow-wrap: anywhere; }
        .input-container { background: white; border: 1px solid #dedede; border-radius: 26px;
            padding: 10px 15px; box-shadow: 0 4px 15px #00000008; }
        .option-button { border: 1px solid #dedede; border-radius: 20px;
            color: #555 !important; background: white !important; padding: 4px 12px;
            font-size: 13px; text-transform: none; }
        .option-button:hover { background: #f5f5f5 !important; }
        .option-button.option-active { background: #e8f0fe !important;
            color: #2563eb !important; border-color: #b7d0fa; }
        .send-button { background: #212121 !important; color: white !important; }
        .chat-item { border-radius: 10px; padding: 8px 12px; cursor: pointer; }
        .chat-item:hover { background: #ececec; }
        .active-chat { background: #e8e8e8; }
        .thinking-text { color: #777; border-left: 2px solid #ddd;
            padding-left: 14px; font-size: 14px; line-height: 1.65; }
        pre { border-radius: 12px; padding: 15px; overflow-x: auto; }
    </style>
    ''')

    def session():
        return sessions[current]

    def toggle_option(name, button):
        if busy:
            return
        options[name] = not options[name]
        if options[name]:
            button.classes(add='option-active')
        else:
            button.classes(remove='option-active')

    def user_message(text):
        with ui.row().classes('w-full justify-end my-3'):
            ui.label(text).classes('user-message')

    @ui.refreshable
    def chat_list():
        for name in sessions:
            style = 'chat-item w-full items-center'
            if name == current:
                style += ' active-chat'
            with ui.row().classes(style).on('click', lambda e, n=name: switch(n)):
                ui.icon('chat_bubble_outline').classes('text-gray-500')
                ui.label(name)

    @ui.refreshable
    def chat_view():
        s = session()
        ui.label(s.stats()).classes('text-xs text-gray-400 self-center')
        if s.summary:
            with ui.expansion('Conversation summary').classes('w-full text-gray-500'):
                ui.markdown(s.summary)
        for m in s.messages:
            if m['role'] == 'user':
                user_message(m['content'])
            else:
                with ui.column().classes('assistant-message my-3'):
                    if m.get('thinking'):
                        with ui.expansion('Thinking completed', icon='psychology').classes('w-full text-gray-500'):
                            ui.markdown(m['thinking']).classes('thinking-text w-full')
                    ui.markdown(m['content']).classes('w-full')

    def set_busy(value):
        nonlocal busy
        busy = value
        for control in (send_btn, think, selective, compact_btn, reset_btn, new_btn):
            if value:
                control.disable()
            else:
                control.enable()

    async def send():
        if busy:
            return
        text = (box.value or '').strip()
        if not text:
            return
        s = session()
        s.thinking = options['thinking']
        s.selective = options['selective']
        box.value = ''
        set_busy(True)
        streamer = s.make_streamer()
        task = None
        try:
            # Display the pending turn separately, exactly once. Do not refresh
            # history until the model has finished writing to it.
            with live:
                user_message(text)
                with ui.column().classes('assistant-message my-3'):
                    with ui.expansion('Thinking...', icon='psychology', value=True).classes('w-full text-gray-500') as reasoning:
                        thought_view = ui.markdown('').classes('thinking-text w-full')
                    reasoning.set_visibility(s.thinking)
                    spinner = ui.spinner('dots', size='md').classes('text-gray-500')
                    answer_view = ui.markdown('').classes('w-full')

            task = asyncio.create_task(run.io_bound(s.chat, text, streamer))
            raw = ''
            collapsed = False
            stream_finished = False
            while not stream_finished:
                # Queue polling is nonblocking; model inference runs in another thread.
                changed = False
                for _ in range(256):
                    try:
                        chunk = streamer.text_queue.get_nowait()
                    except Empty:
                        break
                    if chunk is streamer.stop_signal:
                        stream_finished = True
                        break
                    raw += chunk
                    changed = True
                if changed:
                    thought, answer, answering = split_reply(raw, s.thinking)
                    if thought:
                        reasoning.set_visibility(True)
                        thought_view.set_content(thought)
                    if answering:
                        if not collapsed:
                            reasoning.set_text('Thinking completed')
                            reasoning.value = False
                            collapsed = True
                        if answer:
                            spinner.set_visibility(False)
                            answer_view.set_content(answer)
                # Also exit on generation failure, which may never send a stop signal.
                if task.done() and streamer.text_queue.empty():
                    break
                if not stream_finished:
                    await asyncio.sleep(0.06)
            await task
        except Exception as error:
            ui.notify(f'Error: {error}', type='negative')
        finally:
            live.clear()
            set_busy(False)
            chat_view.refresh()

    async def compact():
        if busy:
            return
        set_busy(True)
        try:
            ui.notify(await run.io_bound(session().compact))
        except Exception as error:
            ui.notify(f'Error: {error}', type='negative')
        finally:
            set_busy(False)
            chat_view.refresh()

    def reset():
        if not busy:
            session().reset()
            chat_view.refresh()

    def new_chat():
        if not busy:
            name = f'Chat {len(sessions) + 1}'
            sessions[name] = ChatSession()
            switch(name)

    def switch(name):
        nonlocal current
        if not busy:
            current = name
            chat_list.refresh()
            chat_view.refresh()

    with ui.left_drawer(value=True, top_corner=True, bottom_corner=True).classes('p-3') as sidebar:
        with ui.row().classes('w-full items-center justify-between mb-4'):
            ui.label('HF Chatbot').classes('text-lg font-bold')
            ui.button(icon='menu_open', on_click=sidebar.toggle).props('flat round color=grey-8')
        new_btn = ui.button('New chat', icon='edit_square', on_click=new_chat).props('flat no-caps color=grey-9').classes('w-full justify-start mb-4')
        ui.label('Your chats').classes('text-xs font-bold text-gray-500 px-3')
        chat_list()

    with ui.header().classes('bg-white text-gray-800 items-center px-4'):
        ui.button(icon='menu', on_click=sidebar.toggle).props('flat round color=grey-8')
        ui.label('HF Chatbot').classes('text-lg font-medium')
        ui.space()
        compact_btn = ui.button('Compact', on_click=compact).props('flat no-caps color=grey-8')
        reset_btn = ui.button('Reset', on_click=reset).props('flat no-caps color=grey-8')

    with ui.column().classes('w-full max-w-3xl mx-auto px-5 pb-8 gap-2'):
        chat_view()
        live = ui.column().classes('w-full gap-2')

    with ui.footer().classes('bg-white text-gray-800 pb-5 pt-2'):
        with ui.column().classes('w-full max-w-3xl mx-auto px-5 gap-2'):
            with ui.column().classes('input-container w-full gap-1'):
                box = ui.textarea(placeholder='Message HF Chatbot').props('borderless autogrow rows=1').classes('w-full').on('keydown.enter.prevent', send)
                with ui.row().classes('w-full items-center justify-between'):
                    with ui.row().classes('items-center gap-2'):
                        think = ui.button('Thinking', icon='psychology', on_click=lambda: toggle_option('thinking', think)).props('flat no-caps').classes('option-button')
                        selective = ui.button('Selective context', icon='layers', on_click=lambda: toggle_option('selective', selective)).props('flat no-caps').classes('option-button')
                    send_btn = ui.button(icon='arrow_upward', on_click=send).props('round unelevated color=grey-10').classes('send-button')


if __name__ in {'__main__', '__mp_main__'}:
    ui.run(root, title='HF Chatbot', reload=False)
