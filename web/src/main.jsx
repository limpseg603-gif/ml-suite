import React from 'react'
import { createRoot } from 'react-dom/client'
import { HashRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { useEffect } from 'react'
import './styles.css'
import { TopBar, Footer } from './ui.jsx'
import Home from './pages/Home.jsx'
import House from './pages/House.jsx'
import Water from './pages/Water.jsx'
import Postal from './pages/Postal.jsx'

function App() {
  const loc = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [loc.pathname])
  return (
    <>
      <TopBar />
      <main className="page">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/house" element={<House />} />
          <Route path="/water" element={<Water />} />
          <Route path="/postal" element={<Postal />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
      <Footer />
    </>
  )
}

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <HashRouter>
      <App />
    </HashRouter>
  </React.StrictMode>,
)
