import { Component, ReactNode } from 'react'
import { AlertCircle } from 'lucide-react'

/** Keeps one bad field from blanking the whole app.
 *
 *  A report artifact that changes shape - a string where a list was expected,
 *  a null where a number was - used to throw during render and take the entire
 *  tree down to a white page, which looks identical to the app being broken.
 *  Failing to one page with a readable message is the honest outcome. */
export class Boundary extends Component<{children:ReactNode, name:string},{error:Error|null}> {
  state:{error:Error|null} = {error:null}
  static getDerivedStateFromError(error:Error){ return {error} }
  componentDidCatch(error:Error){ console.error('Render failed', error) }
  render(){
    if(!this.state.error) return this.props.children
    return <div className="error" role="alert"><AlertCircle/><div>
      <strong>This page could not be displayed</strong>
      <p>{this.props.name} failed to render: {this.state.error.message}</p>
      <p>The other pages are unaffected. This usually means a published report
         changed shape; the underlying artifact is still available through the API.</p>
      <button onClick={()=>this.setState({error:null})}>Try again</button>
    </div></div>
  }
}
