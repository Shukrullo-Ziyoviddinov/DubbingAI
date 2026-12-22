import Dropdown from './Dropdown'

const languages = [{value:'auto',label:'Avtomatik aniqlash'}, {value:'en',label:'Inglizcha'},
  {value:'ru',label:'Ruscha'}, {value:'tr',label:'Turkcha'}, {value:'ko',label:'Koreyscha'}]

export default function LanguageSelector({value, onChange, locked}) {
  return <div className="languages">
    <Dropdown label="Original til" options={languages} value={value} onChange={onChange} disabled={locked}/>
    <Dropdown label="Tarjima tili" options={[{value:'uz',label:'O‘zbekcha'}]} value="uz"/>
  </div>
}
