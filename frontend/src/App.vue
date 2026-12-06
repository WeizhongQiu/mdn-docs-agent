<script setup>
import MarkdownIt from 'markdown-it'
import { computed, nextTick, onMounted, ref, watch } from 'vue'

const markdown = new MarkdownIt({ html: false, linkify: true })
const storageKey = 'mdn-docs-agent:conversation-id'
const conversationId = ref(localStorage.getItem(storageKey) ?? '')
const turns = ref([])
const draft = ref('')
const pendingQuestion = ref('')
const loadingHistory = ref(false)
const error = ref('')
const transcript = ref(null)
const questionInput = ref(null)
const sourceDialog = ref(null)
const sourcePreview = ref(null)

const busy = computed(() => loadingHistory.value || Boolean(pendingQuestion.value))
const visibleTurns = computed(() => {
  if (!pendingQuestion.value) return turns.value
  return [...turns.value, { question: pendingQuestion.value, reply: null }]
})

function renderTurn(turn) {
  const documents = new Map()
  for (const source of turn.reply.sources) {
    const key = source.source_path || source.chunk_id
    if (!documents.has(key)) documents.set(key, source)
  }

  return { ...turn, html: markdown.render(turn.reply.text), sources: [...documents.values()] }
}

function rememberConversation(id) {
  conversationId.value = id
  if (id) {
    localStorage.setItem(storageKey, id)
  } else {
    localStorage.removeItem(storageKey)
  }
}

async function request(path, options) {
  let response
  try {
    response = await fetch(path, options)
  } catch {
    throw new Error('无法连接到问答服务。')
  }
  if (response.status === 404 && options?.method === 'POST') {
    throw new Error('这段对话已不存在，请点击「新对话」。')
  }
  if (!response.ok) {
    throw new Error('问答服务请求失败（HTTP ' + response.status + '）。')
  }
  return response.json()
}

async function loadHistory() {
  if (!conversationId.value) return

  loadingHistory.value = true
  try {
    const params = new URLSearchParams({ conversation_id: conversationId.value })
    const history = await request('/api/history?' + params)
    turns.value = history.map(renderTurn)
    if (turns.value.length === 0) rememberConversation('')
  } catch (cause) {
    error.value = '加载对话历史失败。' + cause.message
  } finally {
    loadingHistory.value = false
  }
}

async function sendQuestion() {
  const question = draft.value.trim()
  if (!question || busy.value) return

  error.value = ''
  pendingQuestion.value = question
  draft.value = ''
  try {
    const reply = await request('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, conversation_id: conversationId.value }),
    })
    rememberConversation(reply.conversation_id)
    turns.value = [...turns.value, renderTurn({ question, reply })]
  } catch (cause) {
    error.value = cause.message
    draft.value = question
  } finally {
    pendingQuestion.value = ''
  }
}

function newConversation() {
  rememberConversation('')
  turns.value = []
  error.value = ''
  questionInput.value?.focus()
}

async function openSource(source) {
  const controller = new AbortController()
  sourcePreview.value = {
    controller,
    path: source.source_path,
    title: source.title || source.source_path,
    loading: true,
    error: '',
    html: '',
  }
  const preview = sourcePreview.value
  await nextTick()
  sourceDialog.value.showModal()

  try {
    const params = new URLSearchParams({ source_path: preview.path })
    const document = await request('/api/source?' + params, { signal: controller.signal })
    preview.title = document.title || preview.title
    preview.html = markdown.render(document.text)
  } catch (cause) {
    if (!controller.signal.aborted) preview.error = '加载来源失败。' + cause.message
  } finally {
    preview.loading = false
  }
}

function closeSource() {
  sourcePreview.value?.controller.abort()
  sourcePreview.value = null
}

onMounted(loadHistory)

watch(visibleTurns, () => {
  if (transcript.value) transcript.value.scrollTop = transcript.value.scrollHeight
}, { flush: 'post' })
</script>

<template>
  <main class="chat">
    <header class="header">
      <h1>MDN 文档助手</h1>
      <button type="button" :disabled="busy" @click="newConversation">新对话</button>
    </header>

    <section ref="transcript" class="transcript" role="log" aria-label="对话记录" tabindex="0">
      <p v-if="loadingHistory" class="empty" role="status">正在加载对话…</p>
      <p v-else-if="!visibleTurns.length" class="empty">输入一个 MDN 相关的问题。</p>

      <article v-for="(turn, index) in visibleTurns" :key="index" class="turn">
        <p class="question">{{ turn.question }}</p>
        <div class="answer">
          <div v-if="turn.reply" class="markdown" v-html="turn.html"></div>
          <p v-else class="pending" role="status">正在回答…</p>

          <div v-if="turn.sources?.length" class="sources">
            <span>来源</span>
            <ul>
              <li v-for="source in turn.sources" :key="source.source_path || source.chunk_id">
                <button
                  v-if="source.source_path"
                  class="source-link"
                  type="button"
                  @click="openSource(source)"
                >{{ source.title || source.source_path }}</button>
                <span v-else>{{ source.title || source.chunk_id }}</span>
              </li>
            </ul>
          </div>
        </div>
      </article>
    </section>

    <form class="composer" @submit.prevent="sendQuestion">
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <div class="input-row">
        <textarea
          ref="questionInput"
          v-model="draft"
          rows="2"
          aria-label="问题"
          placeholder="输入问题…"
          :disabled="busy"
        ></textarea>
        <button class="send" type="submit" :disabled="busy || !draft.trim()">发送</button>
      </div>
    </form>

    <dialog ref="sourceDialog" class="source-dialog" aria-labelledby="source-title" @close="closeSource">
      <template v-if="sourcePreview">
        <header class="source-header">
          <div>
            <h2 id="source-title">{{ sourcePreview.title }}</h2>
            <code>{{ sourcePreview.path }}</code>
          </div>
          <form method="dialog">
            <button type="submit" autofocus>关闭</button>
          </form>
        </header>
        <section class="source-body">
          <p v-if="sourcePreview.loading" role="status">正在读取来源…</p>
          <p v-else-if="sourcePreview.error" class="error" role="alert">{{ sourcePreview.error }}</p>
          <div v-else class="markdown" v-html="sourcePreview.html"></div>
        </section>
      </template>
    </dialog>
  </main>
</template>
