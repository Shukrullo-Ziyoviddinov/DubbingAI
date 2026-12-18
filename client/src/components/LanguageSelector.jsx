export default function LanguageSelector({value, onChange, locked}) {
  return <div className="languages">
    <label>Original til<select disabled={locked} value={value} onChange={e=>onChange(e.target.value)}>
      <option value="auto">Avtomatik aniqlash</option><option value="en">Inglizcha</option>
      <option value="ru">Ruscha</option><option value="tr">Turkcha</option><option value="ko">Koreyscha</option>
    </select></label>
    <label>Tarjima tili<select disabled><option>O‘zbekcha</option></select></label>
  </div>
}
